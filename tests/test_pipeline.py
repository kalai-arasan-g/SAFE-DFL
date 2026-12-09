"""Tests on synthetic bhavcopy files in both formats (no network needed)."""
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl_data.bhavcopy import BhavcopyConfig, build_daily_table, file_url, parse_file, raw_path  # noqa: E402
from safedfl_data.panel import daily_returns, monthly_panel, universe, verify_adjustments  # noqa: E402


def _zip(path: Path, name: str, df: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, df.to_csv(index=False))
    path.write_bytes(buf.getvalue())


def legacy_frame(d: date, rows):
    return pd.DataFrame([{"SYMBOL": s, "SERIES": ser, "OPEN": c, "HIGH": c, "LOW": c, "CLOSE": c,
                          "LAST": c, "PREVCLOSE": pc, "TOTTRDQTY": 100, "TOTTRDVAL": tv,
                          "TIMESTAMP": d.strftime("%d-%b-%Y").upper(), "TOTALTRADES": 10, "ISIN": isin}
                         for s, ser, isin, c, pc, tv in rows])


def udiff_frame(d: date, rows):
    return pd.DataFrame([{"TradDt": d.isoformat(), "BizDt": d.isoformat(), "Sgmt": "CM", "Src": "NSE",
                          "FinInstrmTp": "STK", "ISIN": isin, "TckrSymb": s, "SctySrs": ser,
                          "OpnPric": c, "HghPric": c, "LwPric": c, "ClsPric": c, "LastPric": c,
                          "PrvsClsgPric": pc, "TtlTradgVol": 100, "TtlTrfVal": tv,
                          "TtlNbOfTxsExctd": 10} for s, ser, isin, c, pc, tv in rows])


def test_urls():
    cfg = BhavcopyConfig()
    assert file_url(date(2010, 1, 4), cfg).endswith("/2010/JAN/cm04JAN2010bhav.csv.zip")
    assert file_url(date(2025, 12, 31), cfg).endswith("BhavCopy_NSE_CM_0_0_0_20251231_F_0000.csv.zip")


def test_parse_and_returns(tmp_path):
    cfg = BhavcopyConfig(raw_dir=tmp_path / "raw")
    # legacy day, then a split day (prev close halved by the exchange), then a UDiFF day
    d1, d2, d3 = date(2024, 7, 4), date(2024, 7, 5), date(2024, 7, 8)
    _zip(raw_path(d1, cfg), "cm04JUL2024bhav.csv", legacy_frame(d1, [
        ("AAA", "EQ", "INE000A01", 200.0, 190.0, 1e7), ("BBB", "EQ", "INE000B01", 50.0, 50.0, 5e6)]))
    _zip(raw_path(d2, cfg), "cm05JUL2024bhav.csv", legacy_frame(d2, [
        ("AAA", "EQ", "INE000A01", 105.0, 100.0, 1e7), ("BBB", "BE", "INE000B01", 51.0, 50.0, 5e6)]))
    _zip(raw_path(d3, cfg), "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv", udiff_frame(d3, [
        ("AAA", "EQ", "INE000A01", 110.25, 105.0, 1e7), ("BBB", "BE", "INE000B01", 51.0, 51.0, 5e6)]))
    daily = build_daily_table(cfg)
    assert len(daily) == 6 and set(daily.columns) >= {"close", "prev_close", "isin"}
    rets = daily_returns(daily)
    a = rets[rets["symbol"] == "AAA"].set_index("date")["ret"]
    assert np.isclose(a.loc[pd.Timestamp(d2)], 0.05)       # split handled by adjusted prev close
    assert np.isclose(a.loc[pd.Timestamp(d3)], 0.05)       # continues across format change
    # series change EQ -> BE keeps the same security (same ISIN)
    assert rets[rets["symbol"] == "BBB"]["sid"].nunique() == 1
    # adjustment verification: 2-for-1 split on d2 -> expected factor 0.5
    chk = verify_adjustments(rets, pd.DataFrame({"sid": ["INE000A01"], "ex_date": [pd.Timestamp(d2)],
                                                 "ratio": [0.5]}))
    assert bool(chk["ok"].iloc[0])


def test_dividend_added(tmp_path):
    cfg = BhavcopyConfig(raw_dir=tmp_path / "raw")
    d = date(2023, 3, 1)
    _zip(raw_path(d, cfg), "cm01MAR2023bhav.csv", legacy_frame(d, [("CCC", "EQ", "INE000C01", 98.0, 100.0, 1e6)]))
    rets = daily_returns(build_daily_table(cfg),
                         dividends=pd.DataFrame({"sid": ["INE000C01"], "date": [pd.Timestamp(d)], "dividend": [2.0]}))
    assert np.isclose(rets["ret"].iloc[0], 0.0)


def test_two_digit_year(tmp_path):
    from safedfl_data import bhavcopy
    cfg = BhavcopyConfig(raw_dir=tmp_path / "raw")
    d = date(2020, 7, 13)
    f = legacy_frame(d, [("DDD", "EQ", "INE000D01", 10.0, 9.0, 1e5)])
    f["TIMESTAMP"] = "13-Jul-20"                       # format seen in some 2020 files
    _zip(raw_path(d, cfg), "cm13JUL2020bhav.csv", f)
    out = build_daily_table(cfg)
    assert out["date"].iloc[0] == pd.Timestamp(d)
    assert not any(n.startswith("2020-07-13") for n, _ in bhavcopy.DATE_MISMATCHES)


def test_isin_backfill():
    from safedfl_data.panel import security_id
    daily = pd.DataFrame({"date": pd.to_datetime(["2010-01-04", "2011-01-03", "2009-06-01", "2009-06-01"]),
                          "symbol": ["AAA", "AAA", "OLD", "BBB"],
                          "isin": [pd.NA, "INE000A01", pd.NA, pd.NA]})
    sid = security_id(daily)
    assert sid.iloc[0] == sid.iloc[1] == "INE000A01"          # history not reset when ISINs appear
    assert sid.iloc[2] == "SYM:OLD" and sid.iloc[3] == "SYM:BBB"


def test_universe_point_in_time():
    months = pd.period_range("2020-01", "2021-06", freq="M")
    rows = []
    for k, sid in enumerate(["S1", "S2", "S3"]):
        for i, m in enumerate(months):
            rows.append({"sid": sid, "month": m, "ret": 0.01, "n_days": 20,
                         "med_traded_value": (k + 1) * 1e6 if i < 15 else (3 - k) * 1e6,
                         "close": 100.0, "symbol": sid})
    panel = pd.DataFrame(rows)
    U = universe(panel, pd.Series(20, index=months), n_train=2, n_invest=1, min_history=12)
    first = U[U["month"] == months[11]].set_index("sid")
    assert set(first.index) == {"S3", "S2"} and bool(first.loc["S3", "in_P"])
    # ranking switches only after three months of new data (rolling 3-month median)
    last = U[U["month"] == months[-1]].set_index("sid")
    assert bool(last.loc["S1", "in_P"])


if __name__ == "__main__":
    import tempfile
    test_urls()
    with tempfile.TemporaryDirectory() as t:
        test_parse_and_returns(Path(t))
    with tempfile.TemporaryDirectory() as t:
        test_dividend_added(Path(t))
    with tempfile.TemporaryDirectory() as t:
        test_two_digit_year(Path(t))
    test_isin_backfill()
    test_universe_point_in_time()
    print("all tests passed")
