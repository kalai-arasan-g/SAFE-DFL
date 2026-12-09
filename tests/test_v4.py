"""Version 4: meta-learned decision calibration on walk-forward out-of-sample forecasts."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import testports  # noqa: E402
from safedfl.losses import euler, frozen_se, utility  # noqa: E402
from safedfl.ei_dfl import (Calibrator, calib_group, PathRoller, apply_numpy, learn_theta, month_features,  # noqa: E402
                              walk_forward_forecasts)
from test_step5 import _synthetic  # noqa: E402

GAMMA = 5.0


def _setup(seed=5):
    P, bt, md, ms = _synthetic(seed=seed)
    rng = np.random.default_rng(1)
    mu = {t: 0.01 + 0.004 * rng.normal(size=len(md[t].P_sids)) + 0.01 * md[t].X[:, 0] for t in ms}
    groups = sorted({calib_group(g) for t in ms for g in bt.layer(t).inp.groups})
    gidx = {g: i for i, g in enumerate(groups)}
    feats = {t: month_features(bt, t, list(bt.sigmas[t][0]), gidx) for t in ms}
    return P, bt, md, ms, mu, groups, feats


def test_start_is_two_stage_kappa_and_features():
    P, bt, md, ms, mu, groups, feats = _setup()
    cal = Calibrator(len(groups), 8.0)
    got = apply_numpy(cal, mu, feats)
    for t, m in mu.items():
        assert np.allclose(got[t], m.mean() + 8.0 * (m - m.mean()))
        lq, gi = feats[t]
        assert set(np.unique(lq)) <= {0, 1, 2} and (gi >= 0).all()
        assert list(bt.sigmas[t][0]) == md[t].P_sids        # forecast order = covariance order


def test_path_matches_backtest_accounting():
    P, bt, md, ms, mu, groups, feats = _setup()
    roller = PathRoller(bt, ms[:15], GAMMA)
    with torch.no_grad():
        r = roller.run(lambda t: torch.as_tensor(mu[t], dtype=torch.float64)).numpy()
    path, _ = bt.run({t: mu[t] for t in ms[:15]}, GAMMA, ms[:15], start=dict(
        w=pd.Series(1.0 / len(md[ms[0]].P_sids), index=md[ms[0]].P_sids), w0=0.0, prev_t=None))
    assert np.allclose(r, path["r_net"].values, atol=2e-6), np.abs(r - path["r_net"].values).max()


def test_gradient_wrt_theta_matches_finite_differences():
    P, bt, md, ms, mu, groups, feats = _setup()
    net, _, _ = testports.build(P, bt, ms)
    cal = Calibrator(len(groups), 2.0)
    with torch.no_grad():
        cal.s_liq.copy_(torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64))
    months = ms[:14]
    roller = PathRoller(bt, months, GAMMA)
    mu_t = {t: torch.as_tensor(mu[t], dtype=torch.float64) for t in months}
    R = net.loc[months].values
    r0 = roller.run(lambda t: cal(mu_t[t], *feats[t])).detach()
    se = frozen_se(r0.numpy(), r0.numpy(), R)

    def obj():
        r = roller.run(lambda t: cal(mu_t[t], *feats[t]))
        return -utility(r, GAMMA) + 0.3 * euler(r0, r, R, se)[0] + 0.1 * cal.penalty()   # b held fixed

    g = torch.autograd.grad(obj(), [cal.s0, cal.s_liq])
    for p, gp, i in ((cal.s0, g[0], None), (cal.s_liq, g[1], 1)):
        h = 1e-4
        with torch.no_grad():
            (p if i is None else p[i]).add_(h); lp = float(obj())
            (p if i is None else p[i]).sub_(2 * h); lm = float(obj())
            (p if i is None else p[i]).add_(h)
        fd = (lp - lm) / (2 * h)
        an = float(gp if i is None else gp[i])
        assert abs(an - fd) <= 0.02 * abs(fd) + 1e-7, (an, fd)


def test_learning_improves_objective_and_ridge_shrinks():
    P, bt, md, ms, mu, groups, feats = _setup()
    net, _, _ = testports.build(P, bt, ms)
    oos = {t: mu[t] for t in ms[:24]}
    res = {}
    for ridge in (0.0, 100.0):
        cal, hist = learn_theta(bt, oos, feats, groups, 1.0, GAMMA, net, lam_E=0.3, ridge=ridge, iters=15,
                                lr=0.1, burn=3, log=lambda *a: None)
        res[ridge] = (hist, float(cal.penalty()))
    h = res[0.0][0]
    assert h["loss"].iloc[-1] < h["loss"].iloc[0]
    assert res[100.0][1] < res[0.0][1]


def _panel(P):
    rng = np.random.default_rng(3)
    pan = P.copy()
    pan["x_a"], pan["x_b"], pan["x_c"] = pan["raw_mom12"], pan["raw_hi52"], pan["raw_tvol"]
    z = pd.DataFrame({c: rng.normal(size=pan["month"].nunique()) for c in ["z_short_rate", "z_log_rv", "z_dlog_inr", "z_dlog_brent"]},
                     index=sorted(pan["month"].unique()))
    return pan.join(z, on="month")


def test_walk_forward_is_out_of_sample_and_resumable():
    P, bt, md, ms, *_ = _setup()
    pan = _panel(P)
    s1 = dict(seeds=[0], wd=1e-4, max_epochs=5, patience=2)
    with tempfile.TemporaryDirectory() as t:
        cache = Path(t) / "wf.pkl"
        wf = walk_forward_forecasts(pan, bt, ms, s1, init=24, step=6, log=lambda *a: None, cache=cache)
        assert sorted(wf) == ms[24:]
        # forecasts for a fold must not change when later outcomes change
        pan2 = pan.copy()
        late = pan2["month"] >= ms[30]
        pan2.loc[late, "exret_next"] = pan2.loc[late, "exret_next"] * -3
        torch.manual_seed(0)
        wf2 = walk_forward_forecasts(pan2, bt, ms, s1, init=24, step=6, log=lambda *a: None)
        assert all(np.allclose(wf[m], wf2[m], atol=1e-6) for m in ms[24:30])
        # resume from cache: nothing recomputed
        calls = []
        wf3 = walk_forward_forecasts(pan, bt, ms, s1, init=24, step=6, log=lambda m: calls.append(m), cache=cache)
        assert not calls and sorted(wf3) == sorted(wf)


def test_common_and_meta_end_to_end():
    """run_common (with walk-forward) -> run_meta -> gate, on a small synthetic design."""
    import json
    from types import SimpleNamespace
    from safedfl import pipeline
    P, bt, md, ms, *_ = _setup()
    pan = _panel(P)
    net, _, _ = testports.build(P, bt, ms)
    cfg = dict(method="meta", gamma_rule="implied", kappa_grid=[1, 2, 4],
               stage1=dict(seeds=[0, 1], wd=1e-4, max_epochs=5, patience=2),
               burnin=dict(lengths=[3, 6], full_max_months=120, cap=6),
               meta=dict(init_months=18, step_months=6, iters=4, lr=0.05, burn=2, ridge=0.1),
               grid=[dict(name="A_meta_E0.3", lam_E=0.3, ridge=0.1, wd=0.0, lam_S=0.0),
                     dict(name="E_meta_E0", lam_E=0.0, ridge=0.1, wd=0.0, lam_S=0.0)],
               tuning_seeds=[0], gate=True)
    design = dict(panel_start="2010-01", train_end="2012-07", valid_end="2013-04")
    with tempfile.TemporaryDirectory() as t:
        ctx = SimpleNamespace(cfg=cfg, b_prior=lambda: (0.005, float("inf")), macro=Path(t), res=Path(t))
        common_dir = Path(t) / "tuning" / "common"
        common = pipeline.run_common(ctx, design, pan, P, bt, net, common_dir)
        assert (common_dir / "mu_walk_forward.pkl").exists() and common["kappa"] in (1, 2, 4)
        for conf, seed in pipeline.tune_jobs(ctx):
            c = dict(conf); name = c.pop("name")
            assert pipeline.run_stage2(ctx, design, pan, bt, net, common_dir, Path(t) / "tuning" / f"{name}_seed{seed}", c, seed) == 0
        sm = json.loads((Path(t) / "tuning" / "A_meta_E0.3_seed0" / "summary.json").read_text())
        assert sm["method"] == "meta" and np.isfinite(sm["criterion"]) and sm["n_oos_months"] > 0
        assert abs(sm["val_gain"] - (sm["criterion"] - common["two_stage_val_utility_tuned"])) < 1e-12
        rc = pipeline.step_gate(ctx)
        g = json.loads((Path(t) / "tuning" / "gate.json").read_text())
        assert rc == (0 if g["passed"] else 2) and np.isfinite(g["gain"])
        assert g["passed"] == (sm["val_gain"] > 0)


def test_unlabelled_stocks_share_one_calibration_group():
    P, bt, md, ms, *_ = _setup()
    assert calib_group("U:INE001A01036") == calib_group("U:SYM:NIIT") == "Unclassified"
    assert calib_group("Financial Services") == "Financial Services"
    t = ms[0]
    L = bt.layer(t)
    L.inp.groups[:5] = ["U:a", "U:b", "U:c", "U:d", "U:e"]
    groups = sorted({calib_group(g) for g in L.inp.groups})
    gidx = {g: i for i, g in enumerate(groups)}
    _, gi = month_features(bt, t, list(bt.sigmas[t][0]), gidx)
    assert len(set(gi[:5])) == 1 and gi[0] == gidx["Unclassified"]
    assert len(groups) < 20
