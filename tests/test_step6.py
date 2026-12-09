"""Tests for the main pipeline: refit schedule, test-data lock, evaluation statistics, per-month gamma."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl.evaluate import compare, nw_lrv, perf, pricing_test, stationary_bootstrap_idx  # noqa: E402
from safedfl.schedule import (check_schedule, load_full_panel, refit_design, require_frozen,  # noqa: E402
                                  test_months, write_frozen)
test_months.__test__ = False   # helper imported from pipeline, not a test

BASE = {"panel_start": "1999-01", "train_end": "2005-12", "valid_end": "2007-12"}


def test_schedule():
    tab = check_schedule(BASE, [2007, 2010, 2013, 2016, 2019, 2022], "2025-12")
    assert tab["test_first"].iloc[0] == "2007-12" and tab["test_last"].iloc[-1] == "2025-11"
    d = refit_design(BASE, 2007, "2025-12")
    assert (d["train_end"], d["valid_end"]) == ("2005-12", "2007-12") and len(test_months(d)) == 36
    try:
        check_schedule(BASE, [2007, 2011], "2025-12")
        raise AssertionError("gap not detected")
    except ValueError:
        pass


def test_lock_and_truncation():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        dev = t / "dev.parquet"
        pd.DataFrame({"a": [1, 2]}).to_parquet(dev)
        fz = t / "frozen.json"
        try:
            require_frozen(fz, dev); raise AssertionError("lock missing")
        except PermissionError:
            pass
        write_frozen(fz, {"ei_dfl": {"wd": 1e-4}}, dev)
        assert require_frozen(fz, dev)["ei_dfl"]["wd"] == 1e-4
        rec = json.loads(fz.read_text()); rec["ei_dfl"]["wd"] = 1e-3; fz.write_text(json.dumps(rec))
        try:
            require_frozen(fz, dev); raise AssertionError("edit not detected")
        except PermissionError:
            pass
        full = t / "full.parquet"
        pd.DataFrame({"month": pd.period_range("2025-10", "2026-03", freq="M").astype(str), "x": range(6)}).to_parquet(full)
        p = load_full_panel(full, "2025-12")
        assert p["month"].max() == pd.Period("2025-11", "M")


def test_statistics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2))
    assert np.allclose(nw_lrv(x, lags=0), np.cov(x.T, bias=True))
    idx = stationary_bootstrap_idx(100, 6, rng)
    assert idx.min() >= 0 and idx.max() < 100
    ix = pd.period_range("2008-01", periods=200, freq="M")
    a = pd.Series(rng.normal(0.01, 0.05, 200), index=ix)
    same = compare(a, a, 1.0, draws=200)
    assert same["mean_diff_ann"] == 0 and same["ce_diff_p_boot"] == 1.0
    better = compare(a + 0.01, a, 1.0, draws=300)
    assert better["mean_diff_t_nw"] > 10 and better["sharpe_diff"] > 0 and better["sharpe_diff_p_boot"] < 0.05
    pf = perf(a, 1.0)
    assert pf["months"] == 200 and pf["max_drawdown"] <= 0


def test_pricing_test():
    rng = np.random.default_rng(1)
    ix = pd.period_range("2008-01", periods=240, freq="M")
    e = rng.normal(0, 0.05, 240); e -= e.mean()
    r = pd.Series(0.005 + e, index=ix)                         # mean equals the prior premium
    R = pd.DataFrame({"k1": 0.5 * r, "k2": 1.5 * r}, index=ix)  # spanned by r: priced exactly
    ok = pricing_test(r, R, 0.005, draws=200)
    assert ok["wald"] < 1e-6
    bad = pricing_test(r, R + 0.02, 0.005, draws=200)
    assert bad["p_chi2"] < 0.01 and bad["rms_error_ann"] > 0.1


def test_gamma_by_month():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_step4 as t4
    P, sig, costs, mu, months = t4._bt_data()
    from safedfl.backtest import Backtest
    cstat, aum = pd.Series(0.0015, index=months), pd.Series(1e9, index=months)
    r1, _ = Backtest(P, sig, costs, cstat, aum).run(mu, 5.0, months[:6])
    r2, _ = Backtest(P, sig, costs, cstat, aum).run(mu, {t: 5.0 for t in months}, months[:6])
    assert np.allclose(r1["r_net"], r2["r_net"]) and (r2["gamma"] == 5.0).all()


if __name__ == "__main__":
    test_schedule()
    test_lock_and_truncation()
    test_statistics()
    test_pricing_test()
    test_gamma_by_month()
    print("all step 6 tests passed")
