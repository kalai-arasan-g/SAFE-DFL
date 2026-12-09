"""Tests for Phase 2: cost model, risk model, portfolio layer and its gradients, backtest path."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl.backtest import Backtest, calibrate_gamma, gradient_check  # noqa: E402
from safedfl.costs import aum_path, c_stat, corwin_schultz, fill_spreads, load_schedule, trade_cost  # noqa: E402
from safedfl.layer import MonthInputs, PortfolioLayer, feasibility  # noqa: E402
from safedfl.risk import daily_regressions, month_covariance  # noqa: E402


def test_cost_schedule():
    s = load_schedule()
    pre = c_stat(s, "2003-06-30")
    fees = 0.0005 + 0.000035 + 0.000001
    assert np.isclose(pre, fees + 0.0001 / 2 + 0.08 * fees)
    assert np.isclose(c_stat(s, "2007-06-30") - c_stat(s, "2006-05-31"), 0.00025 + (0.1236 - 0.1224) * fees, atol=1e-9)
    assert c_stat(s, "2012-07-02") < c_stat(s, "2012-06-29")          # STT cut on 1 Jul 2012
    assert 0.0012 < c_stat(s, "2025-06-30") < 0.0025


def _cs_sample(true_s, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(20):
        p = 100.0
        for d in pd.bdate_range("2020-01-01", "2020-06-30"):
            path = p * np.exp(np.cumsum(rng.normal(0, 0.02 / np.sqrt(390), 390)))
            hi, lo = path.max() * (1 + true_s / 2), path.min() * (1 - true_s / 2)
            close = path[-1] * (1 + true_s / 2 * rng.choice([-1, 1]))
            rows.append((f"S{i}", d, hi, lo, close))
            p = path[-1]
    return corwin_schultz(pd.DataFrame(rows, columns=["sid", "date", "high", "low", "close"]))["spread"].median()


def test_corwin_schultz_recovers_spread():
    big, none = _cs_sample(0.01), _cs_sample(0.0)
    assert 0.008 < big < 0.013 and none < 0.003


def test_fill_spreads():
    c = pd.DataFrame({"sid": list("abcdef"), "month": pd.Period("2000-01", "M"),
                      "adv": [1, 2, 3, 4, 5, 6.0], "spread": [0.0, 0.004, np.nan, 0.002, 0.0, 0.001]})
    f = fill_spreads(c).set_index("sid")
    assert f.loc["b", "spread"] == 0.004 and f.loc["a", "spread_filled"] == 1
    assert f.loc["a", "spread"] == 0.004 and f.loc["e", "spread"] == 0.001 and f.loc["c", "spread"] == 0.002
    allzero = fill_spreads(c.assign(spread=0.0))
    assert (allzero["spread"] == 0.005).all()


def test_aum_scaling():
    m = pd.Series(np.r_[np.full(12, 100.0), np.full(12, 400.0)], index=pd.period_range("2000-01", periods=24, freq="M"))
    a = aum_path(m, aum_ref=1000.0)
    assert np.isclose(a.iloc[-1], 1000.0) and np.isclose(a.iloc[11], 250.0)
    assert (aum_path(m, 1000.0, scaled=False) == 1000.0).all()


def _instance(seed=42, N=30, u=0.08):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, 5))
    Sig = A @ np.diag(rng.uniform(0.001, 0.004, 5)) @ A.T + np.diag(rng.uniform(0.002, 0.008, N))
    groups = np.array([f"g{i % 3}" for i in range(N)], dtype=object)
    groups[-4:] = [f"U:{i}" for i in range(4)]
    inp = MonthInputs(Sigma=Sig, c_lin=rng.uniform(0.0008, 0.003, N), k_imp=rng.uniform(0.002, 0.02, N),
                      u=np.full(N, u), groups=groups, sbar=0.40, wbar0=0.10)
    return inp, rng.normal(0.008, 0.01, N), rng.dirichlet(np.ones(N)) * 0.95


def test_layer_constraints_and_gradients():
    for seed in (42, 7, 2026):
        inp, mu, wplus = _instance(seed)
        L = PortfolioLayer(inp)
        assert not L.slack
        w, w0 = L.solve(mu, wplus, 4.0)
        assert abs(w.sum() + w0 - 1) < 1e-7 and -1e-8 <= w0 <= 0.1 + 1e-8
        assert (w <= inp.u + 1e-7).all() and (L.S @ w <= inp.sbar + 1e-7).all()
        chk = gradient_check(L, mu, wplus, 4.0, n_dir=3, seed=seed)
        assert chk["n_free"] > 0
        assert chk["rel_err_median"] < 0.01, chk
        assert chk["adjoint_err"] < 1e-8, chk


def test_layer_slack_when_infeasible():
    inp, mu, wplus = _instance(1, u=0.01)       # 30 stocks x 1% cannot hold 90%
    assert not feasibility(inp)
    L = PortfolioLayer(inp)
    assert L.slack
    w, w0 = L.solve(mu, wplus, 4.0)
    d = L.diagnostics()
    assert d["slack"] and d["slack_used"] > 0.5 and abs(w.sum() + w0 - 1) < 1e-6
    chk = gradient_check(L, mu, wplus, 4.0, n_dir=3, seed=1)
    assert chk["n_free"] > 0 and chk["rel_err_median"] < 0.03, chk      # slack months: flagged and rare


def _risk_data(n=150, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-01", "2016-12-31")
    secs = np.array(["A", "B", "C"])[np.arange(n) % 3]
    beta = rng.uniform(0.6, 1.4, n)
    fm, fs = rng.normal(0.0003, 0.01, len(days)), rng.normal(0, 0.006, (3, len(days)))
    R = np.outer(fm, beta) + fs[np.arange(n) % 3].T + rng.normal(0, 0.015, (len(days), n))
    sids = [f"S{i:03d}" for i in range(n)]
    daily = pd.DataFrame(R, index=days, columns=sids).stack().rename("exret").reset_index()
    daily.columns = ["date", "sid", "exret"]
    months = pd.period_range("2014-01", "2016-12", freq="M")
    panel = pd.DataFrame([(s, m) for m in months for s in sids], columns=["sid", "month"])
    k = dict(zip(sids, range(n)))
    ix = panel["sid"].map(k).values
    panel["tv_3m"] = np.exp(15 + ix * 0.01)
    panel["raw_beta"] = beta[ix]
    panel["sector"] = secs[ix]
    for c in ["mom12", "rev", "tvol", "tv", "amihud"]:
        panel[f"x_{c}"] = rng.uniform(-1, 1, len(panel))
    return daily, panel, pd.DataFrame(R, index=days, columns=sids)


def test_risk_model_calibrated():
    daily, panel, R = _risk_data()
    F, E = daily_regressions(daily, panel)
    assert {"mkt", "sec:A", "sty:mom12"} <= set(F.columns)
    ratios = []
    for t in pd.period_range("2015-01", "2016-11", freq="M"):
        sids, Sig, info = month_covariance(t, panel[panel["month"] == t], F, E)
        assert np.all(np.linalg.eigvalsh(Sig) > 0)
        w = np.ones(len(sids)) / len(sids)
        nxt = R.loc[str(t + 1)][sids]
        realised = float(np.log1p(nxt @ w).sum())
        ratios.append(realised / np.sqrt(w @ Sig @ w))
    z = np.std(ratios)
    assert 0.6 < z < 1.6, z


def _bt_data():
    rng = np.random.default_rng(5)
    months = pd.period_range("2010-01", "2011-12", freq="M")
    rows, sig, cst = [], {}, []
    for t in months:
        sids = [f"S{i:02d}" for i in rng.choice(40, 30, replace=False)]
        for s in sids:
            rows.append(dict(sid=s, month=t, ret_next=rng.normal(0.01, 0.08), rf_next=0.005,
                             cap_group=("g" + s[-1]) if int(s[1:]) % 4 else "U:" + s))
            cst.append(dict(sid=s, month=t, spread=0.004, sigma=0.02, adv=5e8))
        sig[t] = (sids, np.diag(np.full(30, 0.006)) + 0.002)
    P = pd.DataFrame(rows)
    P["exret_next"] = P["ret_next"] - P["rf_next"]
    costs = pd.DataFrame(cst).drop_duplicates(["sid", "month"])
    mu = {t: rng.normal(0.006, 0.01, 30) for t in months}
    return P, sig, costs, mu, months


def test_backtest_path_and_no_look_ahead():
    P, sig, costs, mu, months = _bt_data()
    cstat = pd.Series(0.0015, index=months)
    aum = pd.Series(1e9, index=months)
    bt = Backtest(P, sig, costs, cstat, aum, sbar=0.30)
    res, W = bt.run(mu, 5.0, keep_weights=True)
    assert set(W[months[3]]) == {"w", "wplus", "w0"}
    assert len(res) == len(months)
    assert (res["max_w"] <= 0.05 + 1e-7).all() and (res["max_sector"] <= 0.30 + 1e-7).all()
    assert (res["cost"] > 0).iloc[1:].all() and res["turnover"].iloc[0] > 0.85
    res2, _ = Backtest(P[P["month"] <= months[11]], sig, costs, cstat, aum).run(mu, 5.0)
    pd.testing.assert_series_equal(res["r_net"].iloc[:12], res2["r_net"], rtol=1e-6)
    g, v = calibrate_gamma(bt, mu, 0.15, months[:12], iters=6, log=lambda *a: None)
    assert g > 0


if __name__ == "__main__":
    test_cost_schedule()
    test_corwin_schultz_recovers_spread()
    test_fill_spreads()
    test_aum_scaling()
    test_layer_constraints_and_gradients()
    test_layer_slack_when_infeasible()
    test_risk_model_calibrated()
    test_backtest_path_and_no_look_ahead()
    print("all step 4 tests passed")
