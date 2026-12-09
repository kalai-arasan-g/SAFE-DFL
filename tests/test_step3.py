"""Tests for Step 3 (characteristics, macro, model panel), including a no-look-ahead test."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl_data.exits import complete_monthly_panel  # noqa: E402
from safedfl_data.features import (CHARACTERISTICS, assign_sectors, build_model_panel, impute_sectors, static_sectors, validate_imputation, choose_corr_cutoff,  # noqa: E402
                                 daily_characteristics, macro_states, market_returns,
                                 monthly_characteristics, rank_normalise)
from safedfl_data.panel import monthly_panel, universe  # noqa: E402
from safedfl_data.sources import load_bse_list, load_iima_rf, load_industry, load_series, map_bse_industries, splice_monthly  # noqa: E402


def make_data(n=60, start="2015-01-01", end="2018-12-31", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    m = rng.normal(0.0004, 0.01, len(days))
    betas = np.linspace(0.5, 1.5, n)
    rows = []
    for i in range(n):
        r = betas[i] * m + rng.normal(0, 0.015, len(days))
        price = 100 * np.cumprod(1 + r)
        tv = np.exp(rng.normal(15 + i * 0.05, 0.3, len(days)))
        rows.append(pd.DataFrame({"sid": f"S{i:03d}", "symbol": f"S{i:03d}", "date": days, "ret": r,
                                  "close": price, "traded_value": tv, "n_trades": 100.0}))
    daily = pd.concat(rows, ignore_index=True)
    return daily, pd.Series(m, index=days), betas


def pipeline(daily, mkt_true=None):
    mp = complete_monthly_panel(monthly_panel(daily))
    td = daily.drop_duplicates("date")["date"].dt.to_period("M").value_counts().sort_index()
    U = universe(mp, td, n_train=50, n_invest=20)
    mkt = market_returns(daily, U)
    m = mkt["mkt"] if mkt_true is None else mkt_true
    dc = daily_characteristics(daily, m, U["sid"].unique())
    mc = monthly_characteristics(mp, daily, td)
    return mp, td, U, mkt, dc, mc


def test_momentum_skips_last_month():
    daily, _, _ = make_data(n=3)
    mp = complete_monthly_panel(monthly_panel(daily))
    td = daily.drop_duplicates("date")["date"].dt.to_period("M").value_counts().sort_index()
    mc = monthly_characteristics(mp, daily, td).set_index(["sid", "month"])
    s = mp[mp["sid"] == "S000"].set_index("month")["ret"]
    t = pd.Period("2016-06", "M")
    expect = np.prod(1 + s.loc[t - 11:t - 1]) - 1
    assert np.isclose(mc.loc[("S000", t), "mom12"], expect)
    assert np.isclose(mc.loc[("S000", t), "rev"], s.loc[t])


def test_beta_recovered():
    daily, m, betas = make_data()
    mp, td, U, mkt, dc, mc = pipeline(daily, mkt_true=m)
    last = dc[dc["month"] == pd.Period("2018-12", "M")].set_index("sid")["beta"]
    est = last.reindex([f"S{i:03d}" for i in range(len(betas))])
    true = betas[est.notna().to_numpy()]
    # 252-day Dimson beta (current + lagged market) is noisy: expect high correlation and small bias
    assert np.corrcoef(est.dropna(), true)[0, 1] > 0.8
    assert abs(float(np.mean(est.dropna() - true))) < 0.1
    assert dc["ivol"].dropna().between(0.005, 0.05).all()


def test_rank_normalise():
    df = pd.DataFrame({"month": [1, 1, 1, 2, 2], "a": [3.0, 1.0, 2.0, np.nan, 5.0]})
    x = rank_normalise(df, ["a"])["x_a"].to_numpy()
    assert np.allclose(x[:3], [1.0, -1.0, 0.0]) and np.isnan(x[3])


def test_macro_lags():
    months = pd.period_range("2020-01", "2020-06", freq="M")
    short = pd.Series([4.0, 5.0, 6.0, 7.0, 8.0, 9.0], index=months.to_timestamp())
    g10 = short + 2.0
    days = pd.bdate_range("2019-12-01", "2020-06-30")
    inr = pd.Series(np.linspace(70, 76, len(days)), index=days)
    mac = macro_states({"short_rate": short, "gsec10": g10, "inr_usd": inr, "brent": inr},
                       pd.Series(0.01, index=days), months)
    assert np.isnan(mac.loc[pd.Period("2020-01", "M"), "z_short_rate"])
    assert mac.loc[pd.Period("2020-03", "M"), "z_short_rate"] == 5.0           # February value
    assert np.isclose(mac.loc[pd.Period("2020-03", "M"), "z_term_spread"], 2.0)
    assert np.isclose(mac.loc[pd.Period("2020-03", "M"), "rf"], 1.05 ** (1 / 12) - 1)


def _panel(daily):
    mp, td, U, mkt, dc, mc = pipeline(daily)
    sectors = pd.Series({s: ("A" if int(s[1:]) % 2 else "B") for s in U["sid"].unique()})
    months = pd.period_range(mp["month"].min(), mp["month"].max(), freq="M")
    days = pd.bdate_range(daily["date"].min(), daily["date"].max())
    flat = pd.Series(70.0, index=days)
    mac = macro_states({"short_rate": pd.Series(6.0, index=months.to_timestamp()),
                        "gsec10": pd.Series(7.0, index=months.to_timestamp()), "inr_usd": flat, "brent": flat},
                       mkt["top"], months)
    return build_model_panel(U, dc, mc, sectors, mac, mp), mp


def test_target_alignment_and_columns():
    daily, _, _ = make_data()
    panel, mp = _panel(daily)
    row = panel[(panel["sid"] == "S010") & (panel["month"] == pd.Period("2017-05", "M"))].iloc[0]
    nxt = mp[(mp["sid"] == "S010") & (mp["month"] == pd.Period("2017-06", "M"))]["ret"].iloc[0]
    assert np.isclose(row["ret_next"], nxt)
    assert np.isclose(row["exret_next"], nxt - (1.06 ** (1 / 12) - 1))
    for c in CHARACTERISTICS:
        assert f"x_{c}" in panel and panel[f"x_{c}"].between(-1, 1).all()


def test_no_look_ahead():
    """Features for month t must not change when data after month t are removed or altered."""
    daily, _, _ = make_data()
    full, _ = _panel(daily)
    cut = pd.Timestamp("2017-06-30")
    trunc, _ = _panel(daily[daily["date"] <= cut])
    t = pd.Period("2017-06", "M")
    feat = [c for c in full.columns if c.startswith(("raw_", "x_", "z_"))]
    a = full[full["month"] == t].set_index("sid")[feat].sort_index()
    b = trunc[trunc["month"] == t].set_index("sid")[feat].sort_index()
    assert a.index.equals(b.index)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_sectors_and_sources():
    ind = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "isin": ["I1", pd.NA, "I3"],
                        "industry": ["Financial Services", "Financial Services", "Textiles"]})
    sid_sym = pd.DataFrame({"sid": ["I1", "SYM:BBB", "I9", "I3"], "symbol": ["AAA", "BBB", "ZZZ", "CCC"]})
    s = assign_sectors(sid_sym, ind, min_count=2)
    assert s["I1"] == "Financial Services" and s["SYM:BBB"] == "Financial Services"
    assert s["I9"] == "Unclassified" and s["I3"] == "Other"
    with tempfile.TemporaryDirectory() as t:
        p = Path(t)
        (p / "ind_nifty500list.csv").write_text("Company Name,Industry,Symbol,Series,ISIN Code\nA Ltd,Financial Services,AAA,EQ,I1\n")
        assert load_industry(p)["industry"].iloc[0] == "Financial Services"
        (p / "x.csv").write_text("observation_date,DEXINUS\n2020-01-01,71.2\n2020-01-02,.\n")
        assert len(load_series(p / "x.csv")) == 1


def _sector_data(seed=1, n=90):
    """Three sectors with their own return factor; sector of stock i is i % 3."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", "2017-12-31")
    m = rng.normal(0.0004, 0.01, len(days))
    f = rng.normal(0, 0.008, (3, len(days)))
    rows = []
    for i in range(n):
        r = m + f[i % 3] + rng.normal(0, 0.012, len(days))
        rows.append(pd.DataFrame({"sid": f"S{i:03d}", "symbol": f"S{i:03d}", "date": days, "ret": r,
                                  "close": 100 * np.cumprod(1 + r), "traded_value": np.exp(15 + i * 0.01),
                                  "n_trades": 100.0}))
    daily = pd.concat(rows, ignore_index=True)
    names = ["Banks", "IT", "Metals"]
    truth = pd.Series({f"S{i:03d}": names[i % 3] for i in range(n)})
    hidden = [f"S{i:03d}" for i in range(n) if i % 4 == 0]            # a quarter unlabelled
    static = pd.DataFrame({"sector": truth, "sector_source": "nse"})
    static.loc[hidden, ["sector", "sector_source"]] = ["Unclassified", "none"]
    return daily, truth, hidden, static


def _impute(daily, static):
    mp = complete_monthly_panel(monthly_panel(daily))
    td = daily.drop_duplicates("date")["date"].dt.to_period("M").value_counts().sort_index()
    U = universe(mp, td, n_train=90, n_invest=30)
    mkt = market_returns(daily, U)["mkt"]
    return impute_sectors(daily, U, mkt, static)


def test_sector_imputation_accuracy_and_cap_group():
    daily, truth, hidden, static = _sector_data()
    sec = _impute(daily, static)
    late = sec[(sec["month"] >= pd.Period("2016-06", "M")) & sec["sid"].isin(hidden)]
    assert (late["sector_source"] == "imputed").mean() > 0.95
    assert (late["sector"] == late["sid"].map(truth)).mean() > 0.95
    assert set(sec.loc[sec["sid"].isin(hidden), "sector_imputed"]) <= {0, 1}
    assert (sec.loc[~sec["sid"].isin(hidden), "sector_source"] == "nse").all()
    early = sec[sec["month"] == sec["month"].min()]                       # no history yet
    unc = early[early["sector"] == "Unclassified"]
    assert len(unc) and (unc["cap_group"] == "U:" + unc["sid"]).all()
    lab = sec[sec["sector"] != "Unclassified"]
    assert (lab["cap_group"] == lab["sector"]).all()


def test_sector_imputation_no_look_ahead():
    daily, truth, hidden, static = _sector_data()
    full = _impute(daily, static)
    trunc = _impute(daily[daily["date"] <= pd.Timestamp("2016-09-30")], static)
    t = pd.Period("2016-09", "M")
    a = full[full["month"] == t].set_index("sid")[["sector", "sector_source"]].sort_index()
    b = trunc[trunc["month"] == t].set_index("sid")[["sector", "sector_source"]].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_bse_mapping_and_static_sources():
    nse = pd.DataFrame({"symbol": ["A", "B", "C", "D"], "isin": ["INE000000001", "INE000000002", "INE000000003", "INE000000004"],
                        "industry": ["Financial Services"] * 3 + ["Textiles"]})
    with tempfile.TemporaryDirectory() as t:
        p = Path(t)
        (p / "bse_active.csv").write_text(
            "Security Code,Issuer Name,Security Id,Security Name,Status,Group,Face Value,ISIN No,Instrument,Industry New Name\n"
            "1,a,A,a,Active,A,10,INE000000001,Equity,Banks\n2,b,B,b,Active,A,10,INE000000002,Equity,Banks\n"
            "3,c,C,c,Active,A,10,INE000000003,Equity,Banks\n4,d,D,d,Active,A,10,INE000000004,Equity,Textiles\n")
        (p / "bse_delisted.csv").write_text(
            "Security Code,Issuer Name,Security Id,Security Name,Status,Group,Face Value,ISIN No,Instrument,Industry New Name\n"
            "5,e,E,e,Delisted,Z,10,INE000000005,Equity,Banks\n6,f,F,f,Delisted,Z,10,INE000000006,Equity,Textiles\n"
            "7,g, Ltd,G,g,Delisted,Z,10,INE000000007,Equity,Banks,\n")
        bse = load_bse_list(p)
    assert len(bse) == 7
    assert bse.set_index('isin').loc['INE000000007', 'bse_industry'] == 'Banks'
    mapped, table = map_bse_industries(bse, nse)
    row = table.set_index("bse_industry").loc["Banks"]
    assert row["nse_industry"] == "Financial Services" and row["used"]
    assert not table.set_index("bse_industry").loc["Textiles", "used"]        # only one overlap
    sid_sym = pd.DataFrame({"sid": ["INE000000001", "INE000000005", "INE000000006"], "symbol": ["A", "E", "F"]})
    st = static_sectors(sid_sym, nse, mapped, min_count=1)
    assert st.loc["INE000000001", "sector_source"] == "nse"
    assert tuple(st.loc["INE000000005"]) == ("Financial Services", "bse")
    assert tuple(st.loc["INE000000006"]) == ("Unclassified", "none")



def test_rf_and_splice():
    months = pd.period_range("2010-01", "2012-12", freq="M")
    flat = pd.Series(70.0, index=pd.bdate_range("2009-12-01", "2013-01-31"))
    rf = pd.Series(0.005, index=months[months <= pd.Period("2011-12", "M")])
    mac = macro_states({"short_rate": pd.Series(6.0, index=months), "gsec10": pd.Series(7.0, index=months),
                        "inr_usd": flat, "brent": flat, "rf_monthly": rf}, flat.pct_change(), months)
    assert np.isclose(mac.loc[pd.Period("2011-06", "M"), "rf"], 0.005)
    assert np.isclose(mac.loc[pd.Period("2012-06", "M"), "rf"], 1.06 ** (1 / 12) - 1)    # fallback
    new = pd.Series(7.5, index=pd.period_range("2011-12", "2015-12", freq="M"))
    old = pd.Series(7.0, index=pd.period_range("2000-01", "2017-05", freq="M"))
    sp, diag = splice_monthly(new, old)
    assert diag["overlap_months"] == 49 and np.isclose(diag["mean_diff"], 0.5)
    assert np.isclose(sp[pd.Period("2005-01", "M")], 7.5) and sp.index.min() == pd.Period("2000-01", "M")
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "i.csv"
        f.write_text("Date,SMB,HML,WML,MF,RF\n1993-10,1,1,1,NA,NA\n1993-11,1,1,1,2,0.6114\n")
        r = load_iima_rf(f)
        assert len(r) == 1 and np.isclose(r[pd.Period("1993-11", "M")], 0.006114)



def test_imputation_validation_and_cutoff():
    daily, truth, hidden, static = _sector_data()
    mp = complete_monthly_panel(monthly_panel(daily))
    td = daily.drop_duplicates("date")["date"].dt.to_period("M").value_counts().sort_index()
    U = universe(mp, td, n_train=90, n_invest=30)
    mkt = market_returns(daily, U)["mkt"]
    st = static[~static.index.isin(hidden)].copy()
    for ba in (False, True):
        val = validate_imputation(daily, U, mkt, st, start="2016-01", beta_adjust=ba)
        assert len(val) and val["hit"].mean() > 0.9 and val["impute_corr"].notna().all()
    cut, tab = choose_corr_cutoff(val, target=0.9, min_n=10)
    assert cut is not None and tab["retained"].iloc[0] == 1.0
    sec = impute_sectors(daily, U, mkt, static, min_corr=0.99)
    assert (sec["sector_source"] != "imputed").all() and sec["impute_corr"].notna().any()


if __name__ == "__main__":
    test_momentum_skips_last_month()
    test_beta_recovered()
    test_rank_normalise()
    test_macro_lags()
    test_target_alignment_and_columns()
    test_no_look_ahead()
    test_sectors_and_sources()
    test_sector_imputation_accuracy_and_cap_group()
    test_sector_imputation_no_look_ahead()
    test_bse_mapping_and_static_sources()
    test_rf_and_splice()
    test_imputation_validation_and_cutoff()
    print("all step 3 tests passed")
