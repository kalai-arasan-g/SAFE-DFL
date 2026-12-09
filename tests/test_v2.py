"""Version 2 changes: learnable forecast scale that starts at the two-stage kappa."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl.losses import utility  # noqa: E402
from safedfl.train import mu_dict  # noqa: E402
from test_step5 import _stage2, _synthetic  # noqa: E402


def test_scale_reproduces_two_stage_kappa():
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms)
    base = mu_dict(s2.model, md, ms[:5])
    for k in (1, 4, 32):
        s2.model.set_scale(k)
        got = mu_dict(s2.model, md, ms[:5])
        for t, m in base.items():
            pto = m.mean() + k * (m - m.mean())          # run_common's kappa transform
            assert np.allclose(got[t], pto, atol=1e-6), (k, np.abs(got[t] - pto).max())


def test_stage1_files_without_scale_still_load():
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms)
    st = {k: v for k, v in s2.model.state_dict().items() if k != "log_scale"}
    s2.model.set_scale(8)
    s2.model.load_state_dict(st)
    assert float(s2.model.log_scale) == 0.0


def test_gradient_through_learned_scale():
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms)
    s2.model.set_scale(4.0, learn=True)
    s2.roll_train()
    tau = s2.starts[2]
    st = s2._start_state(tau)
    s2.model.eval()

    def obj():
        r, _, _ = s2.forward_block(tau, st, train_mode=False)
        return -utility(r, 5.0)

    params = [p for p in s2.model.parameters() if p.requires_grad]
    assert any(p is s2.model.log_scale for p in params)
    grads = torch.autograd.grad(obj(), params)
    g_scale = float(grads[[i for i, p in enumerate(params) if p is s2.model.log_scale][0]])
    h = 1e-3      # the scale is float32: smaller steps hit rounding noise
    with torch.no_grad():
        s2.model.log_scale.add_(h); lp = float(obj())
        s2.model.log_scale.sub_(2 * h); lm = float(obj())
        s2.model.log_scale.add_(h)
    fd = (lp - lm) / (2 * h)
    assert abs(g_scale - fd) / max(abs(fd), 1e-10) < 0.02, (g_scale, fd)


def test_stage2_learns_scale_without_weight_decay():
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms, wd=1.0, lr=1e-2, starts_per_epoch=3)
    s2.model.set_scale(4.0, learn=True)
    s2.__init__(s2.model, md, bt, ms[:30], ms[30:], s2.testR, gamma=5.0, Lb=3, Le=12, Ls=12,
                wd=1.0, lr=1e-2, starts_per_epoch=3, log=lambda *a: None)
    groups = s2.opt.param_groups
    assert len(groups) == 2 and groups[1]["weight_decay"] == 0.0 and groups[1]["params"][0] is s2.model.log_scale
    s2.fit(max_epochs=1, patience=5, time_budget_min=10)
    assert s2.epochs[0]["scale"] == 4.0 and abs(s2.epochs[-1]["scale"] - 4.0) > 1e-4
