"""Version 5: fat-tailed (Student-t, nu = 3) robust utility in the meta-calibration objective."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import testports  # noqa: E402
from safedfl.losses import robust_utility, student_t_mean, utility  # noqa: E402
from safedfl.ei_dfl import learn_theta  # noqa: E402
from test_v4 import GAMMA, _setup  # noqa: E402


def test_robust_mean_downweights_tail_months():
    rng = np.random.default_rng(0)
    base = torch.as_tensor(0.01 + 0.04 * rng.normal(size=60))
    crash = torch.cat([base, torch.tensor([-0.45])])
    plain_shift = float(crash.mean() - base.mean())
    robust_shift = float(student_t_mean(crash) - student_t_mean(base))
    assert abs(robust_shift) < 0.2 * abs(plain_shift)
    assert abs(float(student_t_mean(base) - base.mean())) < 0.01       # close to the mean without tails
    # the risk term still charges the crash in full: utility falls by at least the extra variance penalty
    extra_risk = 0.5 * GAMMA * float(crash.var(unbiased=False) - base.var(unbiased=False))
    assert float(robust_utility(crash, GAMMA)) <= float(robust_utility(base, GAMMA)) - 0.9 * extra_risk


def test_robust_mean_gradient():
    rng = np.random.default_rng(1)
    r = torch.as_tensor(0.01 + 0.05 * rng.standard_t(3, size=41), dtype=torch.float64).requires_grad_(True)
    g = torch.autograd.grad(robust_utility(r, GAMMA), r)[0]
    for i in (0, 7, 23):
        h = 1e-7
        rp, rm = r.detach().clone(), r.detach().clone()
        rp[i] += h; rm[i] -= h
        fd = (float(robust_utility(rp, GAMMA)) - float(robust_utility(rm, GAMMA))) / (2 * h)
        assert abs(float(g[i]) - fd) < 1e-4 * max(1.0, abs(fd)), (i, float(g[i]), fd)


def test_meta_with_student_t_objective():
    P, bt, md, ms, mu, groups, feats = _setup()
    net, _, _ = testports.build(P, bt, ms)
    oos = {t: mu[t] for t in ms[:24]}
    cal, hist = learn_theta(bt, oos, feats, groups, 1.0, GAMMA, net, lam_E=0.3, ridge=0.1, iters=10, lr=0.1,
                            burn=3, objective="student_t", nu=3.0, log=lambda *a: None)
    assert hist["loss"].iloc[-1] < hist["loss"].iloc[0]
    assert {"objective", "utility"} <= set(hist.columns)
    assert not np.allclose(hist["objective"], hist["utility"])
