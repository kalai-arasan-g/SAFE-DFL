"""Robustness package: scenario backtests, alpha regression, variants, Stage 1 reuse."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import robust  # noqa: E402
from test_v4 import _panel, _setup  # noqa: E402


def _ctx(t):
    return SimpleNamespace(ref=Path(t), cfg=dict(meta=dict(nu=3.0, objective="student_t"), stage2=dict(b_prior=[0.005, "inf"]),
                                              refit_years=[2007, 2010]))


def test_scenarios_change_only_what_they_should():
    P, bt, md, ms, mu, groups, feats = _setup()
    t = ms[5]
    with tempfile.TemporaryDirectory() as d:
        ctx = _ctx(d)
        base = robust.scenario_backtest(ctx, bt, P, {})
        a, b = bt.month_inputs(t), base.month_inputs(t)
        assert np.allclose(a.c_lin, b.c_lin) and np.allclose(a.u, b.u) and a.sbar == b.sbar
        x2 = robust.scenario_backtest(ctx, bt, P, {"cost_mult": 2.0}).month_inputs(t)
        assert np.allclose(x2.c_lin, 2 * a.c_lin) and np.allclose(x2.k_imp, 2 * a.k_imp)
        assert robust.scenario_backtest(ctx, bt, P, {"sbar": 1.0}).month_inputs(t).sbar == 1.0
        r5 = robust.scenario_backtest(ctx, bt, P, {"rho": 0.05}).month_inputs(t)
        assert (r5.u <= a.u + 1e-12).all()
        fx = robust.scenario_backtest(ctx, bt, P, {"aum_fixed": 5e9})
        assert (fx.aum == 5e9).all()
        br = robust.scenario_backtest(ctx, bt, P, {"brokerage": 0.0010})
        assert (br.cstat > bt.cstat - 1e-12).all()
        # the base scenario reproduces the original portfolio path exactly
        start = dict(w=pd.Series(1.0 / len(md[ms[0]].P_sids), index=md[ms[0]].P_sids), w0=0.0, prev_t=None)
        p0, _ = bt.run({m: mu[m] for m in ms[:10]}, 5.0, ms[:10], start=start)
        p1, _ = base.run({m: mu[m] for m in ms[:10]}, 5.0, ms[:10], start=start)
        assert np.allclose(p0["r_net"].values, p1["r_net"].values, atol=1e-10)


def test_alpha_matches_ols_and_hac():
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.01, 0.07, 200))
    y = 0.004 + 0.6 * x + pd.Series(rng.normal(0, 0.03, 200))
    a = robust.alpha_nw(y, x)
    L = int(np.floor(4 * (200 / 100) ** (2 / 9)))
    f = sm.OLS(y.values, sm.add_constant(x.values)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    assert abs(a["alpha_ann"] - 12 * f.params[0]) < 1e-10 and abs(a["beta"] - f.params[1]) < 1e-10
    assert abs(a["alpha_t"] - f.tvalues[0]) < 0.02 * abs(f.tvalues[0])


def test_variants_do_not_touch_the_main_config():
    with tempfile.TemporaryDirectory() as d:
        ctx = _ctx(d)
        c2 = robust.variant_ctx(ctx, "mu0_0.008")
        c3 = robust.variant_ctx(ctx, "nu_5")
        assert c2.cfg["stage2"]["b_prior"][0] == 0.008 and ctx.cfg["stage2"]["b_prior"][0] == 0.005
        assert c3.cfg["meta"]["nu"] == 5.0 and ctx.cfg["meta"]["nu"] == 3.0
        assert len(robust.param_jobs(ctx)) == len(robust.VARIANTS) * 2


def test_ic():
    rng = np.random.default_rng(1)
    y = rng.normal(size=100)
    assert abs(robust._ic(y, y) - 1) < 1e-12 and abs(robust._ic(-y, y) + 1) < 1e-12
    assert np.isnan(robust._ic(y[:5], y[:5]))


def test_run_common_reuses_stage1():
    from safedfl import pipeline, testports
    P, bt, md, ms, *_ = _setup()
    pan = _panel(P)
    net, _, _ = testports.build(P, bt, ms)
    cfg = dict(method="meta", gamma_rule="implied", kappa_grid=[1, 2], stage1=dict(seeds=[0], wd=1e-4, max_epochs=3, patience=2),
               burnin=dict(lengths=[3], full_max_months=120, cap=3), meta=dict(init_months=18, step_months=6, iters=2, lr=0.05, burn=2, ridge=0.1))
    design = dict(panel_start="2010-01", train_end="2012-07", valid_end="2013-04")
    with tempfile.TemporaryDirectory() as t:
        mk = lambda mu0: SimpleNamespace(cfg=cfg, b_prior=lambda: (mu0, float("inf")), macro=Path(t), res=Path(t))
        a, b = Path(t) / "a", Path(t) / "b"
        ca = pipeline.run_common(mk(0.005), design, pan, P, bt, net, a)
        b.mkdir()
        for f in ("stage1_ensemble.pt", "mu_walk_forward.pkl"):
            (b / f).write_bytes((a / f).read_bytes())
        cb = pipeline.run_common(mk(0.008), design, pan, P, bt, net, b)
        assert abs(cb["gamma"] / ca["gamma"] - 0.008 / 0.005) < 1e-9          # gamma moves with mu0
        assert ca["stage1_val_rnc"] == cb["stage1_val_rnc"]                    # same Stage 1, not retrained
        assert (a / "mu_walk_forward.pkl").read_bytes() == (b / "mu_walk_forward.pkl").read_bytes()


def test_paths_and_summary():
    from safedfl import testports
    P, bt, md, ms, mu, groups, feats = _setup()
    warm, test = ms[:4], ms[4:30]
    owner = {t: 1 for t in warm} | {t: (1 if t < ms[16] else 2) for t in test}
    mus = {1: {str(t): mu[t] for t in ms}, 2: {str(t): 2 * mu[t] for t in ms}}
    gamma = {t: 5.0 for t in warm + test}
    p = robust.run_path(bt, mus, owner, gamma, warm, test)
    assert list(p.index) == [t + 1 for t in test]
    net, _, _ = testports.build(P, bt, warm + test)
    net = net.loc[test]; net.index = net.index + 1
    R = pd.DataFrame({"ei_dfl": p["r_net"], "s_pto": p["r_net"] * 0.9, "market_ew": net["ew"]})
    tab = robust.summarise(R, {"ei_dfl": p}, pd.Series(5.0, index=R.index), dict(draws=200, mean_block=6)).set_index("strategy")
    assert {"sharpe", "vs_s_pto_sharpe_diff_p_boot", "vs_ew_alpha_t"} <= set(tab.columns)
    assert np.isfinite(tab.loc["ei_dfl", "vs_ew_alpha_ann"])
