"""Tests for Step 2 (corporate actions, symbol links, exits, audit) on synthetic data."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl_data.audit import coverage_audit, fix_traded_value_units, traded_value_units  # noqa: E402
from safedfl_data.corporate import (apply_corporate_actions, corporate_events, load_corporate_actions,  # noqa: E402
                                  parse_subject, unexplained_adjustments)
from safedfl_data.exits import (apply_exits, classify_exits, complete_monthly_panel,  # noqa: E402
                              link_symbol_changes, load_symbol_changes)
from safedfl_data.panel import daily_returns, monthly_panel  # noqa: E402


def T(s):
    return pd.Timestamp(s)


def test_parse_subject():
    ev = parse_subject("Final Dividend - Rs 3 Per Share And Special Dividend - Rs 2 Per Share")
    assert [e["amount"] for e in ev if e["type"] == "dividend"] == [3.0, 2.0]
    assert parse_subject("Interim Dividend - Re 0.50 Per Share")[0]["amount"] == 0.5
    assert parse_subject("DIV-RS.2.5 PER SHARE")[0]["amount"] == 2.5
    assert np.isclose(parse_subject("Dividend - 25%", face_value=10)[0]["amount"], 2.5)
    b = [e for e in parse_subject("Bonus 1:1") if e["type"] == "bonus"][0]
    assert np.isclose(b["factor"], 0.5)
    b = [e for e in parse_subject("Bonus 3:2") if e["type"] == "bonus"][0]
    assert np.isclose(b["factor"], 0.4)
    sp = [e for e in parse_subject("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share")
          if e["type"] == "split"][0]
    assert np.isclose(sp["factor"], 0.1)
    co = [e for e in parse_subject("Consolidation of shares from Rs 1/- per share to Rs 10/- per share")
          if e["type"] == "consolidation"][0]
    assert np.isclose(co["factor"], 10.0)
    assert parse_subject("Scheme of Amalgamation")[0]["type"] == "scheme"
    assert parse_subject("Annual General Meeting")[0]["type"] == "other"


def _daily(rows):
    df = pd.DataFrame(rows, columns=["date", "symbol", "series", "isin", "close", "prev_close"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "last"]:
        df[c] = df["close"]
    df["volume"] = 1000.0
    df["traded_value"] = df["close"] * 1000.0
    df["n_trades"] = 10.0
    return df


def test_apply_corporate_actions():
    daily = _daily([
        ("2020-01-01", "AAA", "EQ", "I1", 100.0, 99.0),
        ("2020-01-02", "AAA", "EQ", "I1", 51.0, 50.0),     # 1:1 bonus, exchange adjusted: ok
        ("2020-01-03", "AAA", "EQ", "I1", 50.0, 51.0),
        ("2020-01-06", "AAA", "EQ", "I1", 49.0, 50.0),     # dividend Rs 2, prev close not adjusted
        ("2020-01-01", "BBB", "EQ", "I2", 200.0, 200.0),
        ("2020-01-02", "BBB", "EQ", "I2", 100.0, 200.0),   # 2-for-1 split NOT adjusted by exchange
        ("2020-01-03", "BBB", "EQ", "I2", 100.0, 100.0),
        ("2020-01-06", "BBB", "EQ", "I2", 102.0, 95.0),    # unexplained adjustment (e.g. rights)
    ])
    rets = daily_returns(daily)
    ca = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "isin": ["I1", "I1", pd.NA],
                       "ex_date": [T("2020-01-02"), T("2020-01-04"), T("2020-01-02")],
                       "subject": ["Bonus 1:1", "Dividend - Rs 2 Per Share",
                                   "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share"],
                       "face_value": [10.0, 10.0, 10.0], "series": "EQ"})
    ev = corporate_events(ca, rets)
    assert ev["sid"].notna().all()
    r, log = apply_corporate_actions(rets, ev)
    g = r.set_index(["sid", "date"])["ret"]
    assert np.isclose(g[("I1", T("2020-01-02"))], 0.02)                 # verified bonus
    assert np.isclose(g[("I1", T("2020-01-06"))], (49 + 2) / 50 - 1)     # dividend on next trading day
    assert np.isclose(g[("I2", T("2020-01-02"))], 0.0)                   # split corrected
    acts = set(log["action"])
    assert {"factor verified", "factor corrected", "dividend added"} <= acts
    un = unexplained_adjustments(r)
    assert list(un["date"]) == [T("2020-01-06")] and un["sid"].iloc[0] == "I2"


def test_load_corporate_actions_json_and_csv():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "ca_2020.json").write_text(json.dumps([
            {"symbol": "AAA", "series": "EQ", "subject": "Bonus 1:1", "exDate": "02-Jan-2020",
             "faceVal": "10", "isin": "I1"}]))
        pd.DataFrame({"SYMBOL": ["BBB"], "SERIES": ["EQ"], "PURPOSE": ["Dividend - Rs 2 Per Share"],
                      "FACE VALUE": ["10"], "EX-DATE": ["06-JAN-2020"]}).to_csv(t / "manual_2020.csv", index=False)
        ca = load_corporate_actions(t)
        assert len(ca) == 2 and set(ca["symbol"]) == {"AAA", "BBB"}
        assert ca["ex_date"].notna().all()


def test_symbol_links():
    daily = _daily([
        ("2005-01-03", "OLDCO", "EQ", pd.NA, 10.0, 10.0),
        ("2005-01-04", "OLDCO", "EQ", pd.NA, 11.0, 10.0),
        ("2005-01-05", "NEWCO", "EQ", pd.NA, 12.1, 11.0),   # renamed: prev close = old last close
        ("2005-01-06", "NEWCO", "EQ", pd.NA, 12.0, 12.1),
        ("2005-01-03", "XCO", "EQ", pd.NA, 5.0, 5.0),
        ("2005-01-06", "YCO", "EQ", pd.NA, 7.0, 7.0),       # unrelated: different price
    ])
    rets = daily_returns(daily)
    out, links = link_symbol_changes(rets, changes=None, infer=True)
    assert len(links) == 1 and links["old_sid"].iloc[0] == "SYM:OLDCO"
    assert out[out["symbol"].isin(["OLDCO", "NEWCO"])]["sid"].nunique() == 1
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "symbolchange.csv"
        p.write_text("SM_NAME,SM_KEY_SYMBOL,SM_NEW_SYMBOL,SM_APPLICABLE_FROM\nOld Co,OLDCO,NEWCO,05-JAN-2005\n")
        ch = load_symbol_changes(p)
        out2, links2 = link_symbol_changes(rets, changes=ch, infer=False)
        assert links2["source"].iloc[0] == "exchange file"
        assert out2[out2["symbol"].isin(["OLDCO", "NEWCO"])]["sid"].nunique() == 1


def test_exits_and_panel():
    rows = []
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    for d in days:
        rows.append((d, "LIVE", "EQ", "IL", 10.0, 10.0))
        if d <= T("2020-03-31"):
            rows.append((d, "MERGED", "EQ", "IM", 20.0, 20.0))
        if d <= T("2020-05-29") and (d < T("2020-03-01") or d.day % 5 == 0):
            rows.append((d, "BADCO", "EQ" if d < T("2020-03-01") else "BE", "IB", 2.0, 2.0))
        if d <= T("2020-06-30") and not (T("2019-06-01") <= d <= T("2019-08-31")):
            rows.append((d, "GAPCO", "EQ", "IG", 5.0, 5.0))
    rets = daily_returns(_daily(rows))
    ev = pd.DataFrame({"sid": ["IM"], "ex_date": [T("2020-03-15")], "type": ["scheme"]})
    ex = classify_exits(rets, listed_symbols={"LIVE"}, listed_isins={"IL"}, end_date="2020-12-31", events=ev,
                        overrides=pd.DataFrame({"symbol": ["GAPCO"], "exit_price": [6.0]}))
    assert ex.loc["IM", "exit_type"] == "merger" and ex.loc["IM", "exit_return"] == 0.0
    assert ex.loc["IB", "exit_type"] == "compulsory" and np.isclose(ex.loc["IB", "exit_return"], -0.30)
    assert ex.loc["IG", "source"] == "manual override" and np.isclose(ex.loc["IG", "exit_return"], 0.2)
    assert "IL" not in ex.index
    mp = complete_monthly_panel(monthly_panel(rets))
    gap = mp[(mp["sid"] == "IG") & (mp["month"] == pd.Period("2019-07"))]
    assert bool(gap["no_trade"].iloc[0]) and gap["ret"].iloc[0] == 0.0
    mp2 = apply_exits(mp, ex)
    row = mp2[(mp2["sid"] == "IB") & (mp2["month"] == pd.Period("2020-06"))]
    assert np.isclose(row["ret"].iloc[0], -0.30) and row["exit_type"].iloc[0] == "compulsory"


def test_mixed_date_resolution():
    daily = _daily([("2020-01-01", "AAA", "EQ", pd.NA, 100.0, 99.0), ("2020-01-02", "AAA", "EQ", pd.NA, 51.0, 50.0)])
    daily["date"] = daily["date"].astype("datetime64[ms]")          # as read back from parquet
    rets = daily_returns(daily)
    ca = pd.DataFrame({"symbol": ["AAA"], "isin": [pd.NA], "ex_date": [T("2020-01-02")],
                       "subject": ["Bonus 1:1"], "face_value": [10.0], "series": "EQ"})
    _, log = apply_corporate_actions(rets, corporate_events(ca, rets))
    assert log["action"].iloc[0] == "factor verified"


def test_units_and_audit():
    daily = _daily([("2023-01-02", "A", "EQ", "I", 100.0, 100.0), ("2024-07-08", "A", "EQ", "I", 100.0, 100.0)])
    daily.loc[1, "traded_value"] = daily.loc[1, "traded_value"] / 1e5        # lakhs in one year
    u = traded_value_units(daily)
    assert u.loc[2023, "scale_fix"] == 1.0 and u.loc[2024, "scale_fix"] == 1e5
    assert u.loc[2024, "status"] == "rescaled"
    odd = daily.copy(); odd.loc[1, "traded_value"] = odd.loc[1, "traded_value"] * 400   # not a power of ten
    assert traded_value_units(odd).loc[2024, "status"] == "UNEXPECTED: check"
    fixed = fix_traded_value_units(daily, u)
    assert np.allclose(fixed["traded_value"], 1e5)
    rets = daily_returns(daily)
    tab = coverage_audit(daily, rets, [("2024-07-08.csv.zip", "x")], pd.DataFrame(columns=["ex_date"]),
                         pd.DataFrame(), None, None, None, None, None, None)
    assert tab.loc[2024, "files_excluded"] == 1 and "weekdays_without_file" in tab


def test_gap_sessions():
    from safedfl_data.gaps import bridge_gaps, find_gap_dates, session_candidates
    rows = []
    for s, p in [("A", 100.0), ("B", 50.0), ("C", 20.0)]:
        rows += [("2020-01-30", s, "EQ", s, p, p), ("2020-01-31", s, "EQ", s, p, p),
                 # Saturday 1 Feb session missing; Monday's previous close is the Saturday close (+5%)
                 ("2020-02-03", s, "EQ", s, p * 1.05 * 1.01, p * 1.05)]
    rets = daily_returns(_daily(rows))
    rets["ca_flag"] = ""
    un = unexplained_adjustments(rets)
    gaps = find_gap_dates(un, rets)
    assert list(gaps.index) == [T("2020-02-03")]
    cand = session_candidates(gaps.index, rets["date"])
    assert set(cand["candidate"]) == {T("2020-02-01"), T("2020-02-02")}
    fixed = bridge_gaps(rets, gaps.index)
    r = fixed[fixed["date"] == T("2020-02-03")]["ret"]
    assert np.allclose(r, 1.05 * 1.01 - 1)          # the missing session's move is kept


def test_path_returns():
    from safedfl_data.returns import path_returns
    # stock trades in EQ and BE, alternating; exchange previous close refers to the same series
    daily = _daily([
        ("2001-07-02", "X", "EQ", pd.NA, 10.00, 9.80),
        ("2001-07-03", "X", "BE", pd.NA, 11.00, 10.50),   # only BE trades; BE previous close 10.50
        ("2001-07-04", "X", "EQ", pd.NA, 12.00, 10.00),   # EQ previous close = last EQ close (10.00)
        ("2001-07-05", "X", "EQ", pd.NA, 6.10, 6.00),     # 1:1 bonus, no action record (pre-2006):
    ])                                                     # exchange adjusts prev close 12 -> 6
    r = path_returns(daily).set_index("date")["ret"]
    assert np.isclose(r[T("2001-07-03")], 0.10)            # 10 -> 11 along the path
    assert np.isclose(r[T("2001-07-04")], 12 / 11 - 1)     # 11 -> 12, not 10 -> 12 (no double count)
    assert np.isclose(r[T("2001-07-05")], 6.10 / 6.00 - 1) # genuine adjustment kept
    # compounded path return equals the price change adjusted for the bonus only
    total = np.prod(1 + r.iloc[1:]) - 1
    assert np.isclose(total, (6.10 * 2) / 10.0 - 1)
    # convention where previous close refers to the last close in any series: also no adjustment
    d2 = _daily([("2001-07-02", "Y", "EQ", pd.NA, 10.0, 10.0), ("2001-07-03", "Y", "BE", pd.NA, 11.0, 10.5),
                 ("2001-07-04", "Y", "EQ", pd.NA, 12.0, 11.0)])
    r2 = path_returns(d2).set_index("date")["ret"]
    assert np.isclose(r2[T("2001-07-04")], 12 / 11 - 1)


if __name__ == "__main__":
    test_parse_subject()
    test_apply_corporate_actions()
    test_load_corporate_actions_json_and_csv()
    test_symbol_links()
    test_exits_and_panel()
    test_mixed_date_resolution()
    test_units_and_audit()
    test_gap_sessions()
    test_path_returns()
    print("all step 2 tests passed")
