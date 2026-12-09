"""Version 3: restricted Stage 2 (output layers + scale), L2-SP toward Stage 1, validation gate."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import pipeline  # noqa: E402
from safedfl.train import Stage2  # noqa: E402
from test_step5 import _stage2, _synthetic  # noqa: E402


def _restricted(l2sp, lr=1e-2):
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms)
    model = s2.model
    model.set_scale(4.0, learn=True)
    s2 = Stage2(model, md, bt, ms[:30], ms[30:], s2.testR, gamma=5.0, Lb=3, Le=12, Ls=12, wd=0.0, lr=lr,
                starts_per_epoch=3, trainable="last", l2sp=l2sp, log=lambda *a: None)
    return s2


def test_only_output_layers_and_scale_train():
    s2 = _restricted(0.0)
    m = s2.model
    out_ids = {id(q) for q in m.last_layer_params()}
    for n, q in m.named_parameters():
        assert q.requires_grad == (id(q) in out_ids or n == "log_scale"), n
    body0 = {n: q.detach().clone() for n, q in m.named_parameters() if not q.requires_grad}
    out0 = [q.detach().clone() for q in m.last_layer_params()]
    s2.fit(max_epochs=1, patience=5, time_budget_min=10)
    assert all(torch.equal(body0[n], q) for n, q in m.named_parameters() if n in body0)
    assert any(not torch.equal(a, b) for a, b in zip(out0, m.last_layer_params()))
    opt_params = [q for g in s2.opt.param_groups for q in g["params"]]
    assert all(q.requires_grad for q in opt_params)


def test_l2sp_keeps_weights_near_stage1():
    dist = {}
    for lam in (0.0, 1e5):
        s2 = _restricted(lam, lr=3e-2)
        anchor = [q.detach().clone() for q in s2.model.last_layer_params()]
        s2.fit(max_epochs=1, patience=5, time_budget_min=10)
        dist[lam] = float(sum(((q - a) ** 2).sum() for q, a in zip(s2.model.last_layer_params(), anchor)))
        if lam > 0:
            assert "l2sp_dist" in s2.steps[-1]
    assert dist[1e5] < 0.5 * dist[0.0], dist


def _fake_tuning(tmp, gains, best_epochs):
    cfg = dict(grid=[dict(name="A", lam_E=0.3), dict(name="E", lam_E=0.0)], tuning_seeds=[0, 1], gate=True)
    res = Path(tmp)
    for (name, seed), g in gains.items():
        d = res / "tuning" / f"{name}_seed{seed}"
        d.mkdir(parents=True)
        pd.DataFrame(dict(epoch=[0, 1, 2], criterion=[0.02, 0.02 + g, 0.02])).to_csv(d / "epochs.csv", index=False)
        (d / "summary.json").write_text(json.dumps(dict(best_epoch=best_epochs[(name, seed)], criterion=0.02 + max(g, 0))))
    return SimpleNamespace(res=res, cfg=cfg)


def test_gate():
    keys = [("A", 0), ("A", 1), ("E", 0), ("E", 1)]
    with tempfile.TemporaryDirectory() as t:
        ctx = _fake_tuning(t, dict(zip(keys, [0.002, 0.001, 0.0, 0.0])), dict(zip(keys, [1, 2, 0, 0])))
        assert pipeline.step_gate(ctx) == 0 and json.loads((ctx.res / "tuning" / "gate.json").read_text())["passed"]
    with tempfile.TemporaryDirectory() as t:     # one seed never leaves its starting model: fail
        ctx = _fake_tuning(t, dict(zip(keys, [0.002, 0.0, 0.0, 0.0])), dict(zip(keys, [1, 0, 0, 0])))
        assert pipeline.step_gate(ctx) == 2 and not json.loads((ctx.res / "tuning" / "gate.json").read_text())["passed"]
