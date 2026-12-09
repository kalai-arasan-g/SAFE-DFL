"""Fair-benchmark experiments, Euler-penalty controls and diagnostics."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import scaling_rules as fair, robust, testports  # noqa: E402
from safedfl.ei_dfl import Calibrator, PathRoller, learn_theta  # noqa: E402
from test_v4 import GAMMA, _setup  # noqa: E402

QUIET = dict(log=lambda *a: None)


def _ew(md, t):
    s = md[t].P_sids
    return dict(w=pd.Series(1.0 / len(s), index=s), w0=0.0, prev_t=None)


def test_grid_path_equals_learner_path_at_same_parameters():
    """The grid search evaluates exactly the path the learner optimises (same map, start and accounting)."""
    P, bt, md, ms, mu, groups, feats = _setup()
    months = ms[:12]
    cal = Calibrator(len(groups), 6.0)
    with torch.no_grad():
        cal.a.fill_(0.2)
        r = PathRoller(bt, months, GAMMA).run(lambda t: cal(torch.as_tensor(mu[t], dtype=torch.float64), *feats[t])).numpy()
    p, _ = bt.run({t: fair.calib(mu[t], 6.0, 0.2) for t in months}, GAMMA, months, start=_ew(md, months[0]))
    assert np.allclose(r, p["r_net"].values, atol=2e-6)


def test_roller_turnover_matches_backtest():
    P, bt, md, ms, mu, groups, feats = _setup()
    months = ms[:12]
    roller = PathRoller(bt, months, GAMMA)
    with torch.no_grad():
        roller.run(lambda t: torch.as_tensor(fair.calib(mu[t], 4.0, 0.0), dtype=torch.float64))
    p, _ = bt.run({t: fair.calib(mu[t], 4.0, 0.0) for t in months}, GAMMA, months, start=_ew(md, months[0]))
    assert np.allclose(roller.last_turnover.numpy(), p["turnover"].values, atol=1e-5)


def _learn(**kw):
    P, bt, md, ms, mu, groups, feats = _setup()
    net, _, _ = testports.build(P, bt, ms)
    oos = {t: mu[t] for t in ms[:24]}
    args = dict(lam_E=0.3, ridge=0.1, iters=6, lr=0.1, burn=3, objective="student_t", nu=3.0)
    args.update(kw)
    return learn_theta(bt, oos, feats, groups, 4.0, GAMMA, net, **args, **QUIET)


def test_penalty_default_is_euler_and_controls_run():
    c1, h1 = _learn()
    c2, h2 = _learn(penalty="euler")
    assert np.allclose(h1["loss"], h2["loss"])
    for pen in ("variance", "turnover"):
        c, h = _learn(penalty=pen)
        assert np.isfinite(h["loss"]).all() and np.isfinite(h["euler"]).all()
        # normalised by the start value: the penalty term equals lam_E at iteration 0
        u0 = max(abs(h["objective"].iloc[0]), 0.005)
        assert abs(h["loss"].iloc[0] - (-h["objective"].iloc[0] / u0 + 0.0 + 0.3)) < 1e-8
        assert not np.allclose(h["loss"], h1["loss"])
    try:
        _learn(penalty="nonsense")
        assert False
    except ValueError:
        pass


def test_turnover_penalty_lowers_turnover():
    P, bt, md, ms, mu, groups, feats = _setup()
    _, h0 = _learn(lam_E=0.0, iters=10)
    _, h1 = _learn(penalty="turnover", lam_E=5.0, iters=10)
    assert h1["euler"].iloc[-1] < h1["euler"].iloc[0]


def test_water_fill():
    w = fair.water_fill(np.array([0.5, 0.5, 0.5, 0.5]))
    assert np.allclose(w, 0.25)
    w = fair.water_fill(np.array([0.05, 0.5, 0.5, 0.5]))
    assert abs(w.sum() - 1) < 1e-12 and abs(w[0] - 0.05) < 1e-12 and np.allclose(w[1:], 0.95 / 3)
    w = fair.water_fill(np.array([0.1, 0.1]))
    assert np.allclose(w, 0.1)                    # caps bind: the rest stays in cash


def test_ic_scaled():
    m = np.array([0.0, 0.01, 0.02, 0.03])
    s = np.array([0.1, 0.1, 0.2, 0.2])
    assert np.allclose(fair.ic_scaled(m, s, -0.05), m.mean())
    x = fair.ic_scaled(m, s, 0.05)
    assert np.allclose(x, m.mean() + 0.05 * s * (m - m.mean()) / m.std())


def test_topn_path_limits_and_accounting():
    P, bt, md, ms, mu, groups, feats = _setup()
    warm, test = ms[:3], ms[3:15]
    owner = {t: 0 for t in warm + test}
    mu_by = {0: {str(t): mu[t] for t in warm + test}}
    p = fair.topn_path(bt, mu_by, owner, warm, test, N=10, B=20)
    assert len(p) == len(test) and (p["n_hold"] <= 10).all()
    assert np.allclose(p["r_net"], p["r_gross"] - p["cost"])
    # a constant ranking keeps the same names: turnover after the first month is drift rebalancing only
    const = {0: {str(t): mu[ms[0]] if len(mu[t]) == len(mu[ms[0]]) else mu[t] for t in warm + test}}
    p2 = fair.topn_path(bt, const, owner, warm, test, N=10, B=20)
    assert p2["turnover"].iloc[1:].mean() <= p["turnover"].iloc[1:].mean() + 1e-12


def test_ols_nw_recovers_coefficients():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2000-01", periods=400, freq="M")
    X = pd.DataFrame(rng.normal(0, 0.05, size=(400, 2)), index=idx, columns=["MF", "SMB"])
    y = pd.Series(0.002 + 0.6 * X["MF"] - 0.3 * X["SMB"] + rng.normal(0, 0.001, 400), index=idx)
    d = fair.ols_nw(y, X)
    assert abs(d["alpha_ann"] - 0.024) < 0.003 and abs(d["b_MF"] - 0.6) < 0.01 and abs(d["b_SMB"] + 0.3) < 0.01


def test_new_ablations_registered():
    assert robust.ABLATIONS["variance_penalty"] == {"penalty": "variance"}
    assert robust.ABLATIONS["turnover_penalty"] == {"penalty": "turnover"}
    ctx = SimpleNamespace(cfg=dict(meta=dict(nu=3.0, objective="student_t"), stage2=dict(b_prior=[0.005, "inf"]),
                                   refit_years=[2007, 2010]))
    c2 = robust.variant_ctx(ctx, "turnover_penalty", robust.ABLATIONS)
    assert c2.cfg["meta"]["penalty"] == "turnover" and "penalty" not in ctx.cfg["meta"]
    assert fair.fair_jobs(ctx) == [2007, 2010]


def test_step_robust_fair_end_to_end(tmp_path, monkeypatch):
    """One refit of the fair-benchmark step on synthetic data: grid, choice, forecasts for every variant."""
    import json
    import pickle
    from safedfl import pipeline
    P, bt, md, ms, mu, groups, feats = _setup()
    design = dict(panel_start=str(ms[0]), train_end=str(ms[20]), valid_end=str(ms[26]), year="2007")
    res = tmp_path / "res"
    cdir = res / "refits" / "2007" / "common"
    cdir.mkdir(parents=True)
    (res / "refits" / "2007" / "ei_dfl_seed0").mkdir()
    (cdir / "common.json").write_text(json.dumps(dict(gamma=GAMMA, kappa=4)))
    pickle.dump({str(t): mu[t] for t in ms[8:20]}, open(cdir / "mu_walk_forward.pkl", "wb"))
    pickle.dump({str(t): mu[t] for t in ms[20:30]}, open(cdir / "mu_stage1.pkl", "wb"))
    (res / "refits" / "2007" / "ei_dfl_seed0" / "summary.json").write_text(
        json.dumps(dict(n_oos_months=12, theta=dict(scale=5.0, a=0.1))))
    monkeypatch.setattr(pipeline, "_refit_inputs", lambda ctx, y: ({}, design, None, P, bt, None))
    monkeypatch.setattr(fair, "require_frozen", lambda *a: {})
    monkeypatch.setattr(fair, "KAPPAS", [1.0, 4.0, 16.0])
    monkeypatch.setattr(fair, "LEVELS", [-0.1, 0.0, 0.1])
    ctx = SimpleNamespace(res=res, frozen_path=None, dev_panel=None,
                          cfg=dict(refit_years=[2007], meta=dict(burn=3, nu=3.0)))
    assert fair.fair_unfinished(ctx) == [0]
    assert fair.step_robust_fair(ctx, 0) == 0
    out = res / "robustness" / "fair" / "2007"
    g = pd.read_csv(out / "grid.csv")
    assert len(g) == 9 and np.isfinite(g["robust_utility"]).all()
    ch = json.loads((out / "choice.json").read_text())
    best = g.loc[g["robust_utility"].idxmax()]
    assert ch["grid_kappa_level_kappa"] == best["kappa"] and ch["grid_kappa_level_a"] == best["a"]
    assert ch["n_walk_forward_months"] == 12
    for v in fair.FAIR:
        m = pickle.load(open(out / v / "mu.pkl", "rb"))
        assert set(m) == {str(t) for t in ms[20:30]}
    k, a = ch["grid_kappa_level_kappa"], ch["grid_kappa_level_a"]
    m = pickle.load(open(out / "grid_kappa_level" / "mu.pkl", "rb"))
    assert np.allclose(m[str(ms[22])], fair.calib(mu[ms[22]], k, a))
    assert fair.fair_unfinished(ctx) == []
    assert fair.step_robust_fair(ctx, 0) == 0            # finished: returns at once


def test_diagnostics_and_attribution(tmp_path):
    P, bt, md, ms, mu, groups, feats = _setup()
    warm, test = ms[:3], ms[3:15]
    owner = {t: 0 for t in warm + test}
    idx = pd.PeriodIndex([t + 1 for t in test])
    rng = np.random.default_rng(3)
    macro = tmp_path / "macro"
    macro.mkdir()
    ffi = pd.period_range(idx[0] - 40, idx[-1], freq="M")
    pd.DataFrame(dict(Date=[str(p) + "-28" for p in ffi], MF=rng.normal(0.5, 5, len(ffi)), SMB=rng.normal(0, 3, len(ffi)),
                      HML=rng.normal(0, 3, len(ffi)), WML=rng.normal(0, 3, len(ffi)), RF=0.5)).to_csv(macro / "iima_ff4_monthly.csv", index=False)
    ctx = SimpleNamespace(macro=macro)
    mus = {"ei_dfl": {0: {str(t): mu[t] * 4 for t in warm + test}}, "s_pto": {0: {str(t): mu[t] * 2 for t in warm + test}}}
    p = robust.run_path(bt, {0: mus["ei_dfl"][0]}, owner, GAMMA, warm, test)
    R = pd.DataFrame({"ei_dfl": p["r_net"], "market_ew": p["r_net"] * 0.5 + 0.001})
    fair.diagnostics(ctx, R, {"ei_dfl": p}, tmp_path / "diag")
    d = pd.read_csv(tmp_path / "diag" / "alphas_and_portfolio_stats.csv").set_index("strategy")
    assert {"ff4_alpha_ann", "ff4_b_WML", "capm_b_MF", "gross_mean_ann", "holdings_median", "cash_mean"} <= set(d.columns)
    assert d.loc["ei_dfl", "gross_mean_ann"] >= d.loc["ei_dfl", "net_mean_ann"]
    assert (tmp_path / "diag" / "rolling_beta_36m.csv").exists()
    lab = str(test[4] + 1)
    fair.attribution(ctx, bt, mus, owner, GAMMA, warm, test, tmp_path / "diag", months=[lab], top=5)
    a = pd.read_csv(tmp_path / "diag" / "attribution_top_contributors.csv")
    assert set(a["strategy"]) == {"ei_dfl", "s_pto"} and len(a) == 10
    sub = a[a.strategy == "ei_dfl"]
    assert abs(sub["contribution"].sum() - sub["month_total"].iloc[0]) <= sub["month_total"].abs().iloc[0] + 1e-9


def test_data_sanity_flags_corporate_action_errors(tmp_path):
    from safedfl.pipeline import data_sanity
    p = pd.DataFrame(dict(sid=["A", "B", "C", "D"], symbol=["ZEEL", "X", "Y", "Z"], month=["2014-02", "2014-02", "2014-02", "2015-01"],
                          in_P=[True, True, False, True], ret_next=[21.2, 0.3, 30.0, -0.5]))
    f = tmp_path / "panel.parquet"
    p.to_parquet(f)
    bad = data_sanity(f)
    assert list(bad["symbol"]) == ["ZEEL"] and list(bad["return_month"]) == ["2014-03"]
    p.loc[0, "ret_next"] = -0.08
    p.to_parquet(f)
    assert len(data_sanity(f)) == 0
    assert data_sanity(tmp_path / "missing.parquet") is None
    essar = pd.DataFrame(dict(sid=["INE011A01019"], symbol=["ESSAROIL"], month=["2007-10"], in_P=[True], ret_next=[3.289]))
    essar.to_parquet(f)
    assert len(data_sanity(f)) == 0                     # verified genuine move is allowed
