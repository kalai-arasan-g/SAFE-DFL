"""Tests for the corporate-action fix (Step 2, version 2), built on the cases found in the
December 2026 data checks. Prices are the real closes around each event."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl_data.corporate import (apply_corporate_actions, corporate_events,  # noqa: E402
                                  infer_unrecorded_splits, parse_subject)
from safedfl_data.exits import link_symbol_changes  # noqa: E402
from safedfl_data.returns import path_returns  # noqa: E402


def _daily(rows):
    """rows: (date, symbol, isin, close, prev_close). Calm filler days are added by _path."""
    df = pd.DataFrame(rows, columns=["date", "symbol", "isin", "close", "prev_close"])
    df["date"] = pd.to_datetime(df["date"])
    df["series"] = "EQ"
    for c in ["open", "high", "low", "last"]:
        df[c] = df["close"]
    df["volume"] = 1000.0
    df["traded_value"] = df["close"] * 1000.0
    df["n_trades"] = 10.0
    return df


def _path(symbol, isin, start, closes, prev_first=None, isins=None):
    """A daily path with the exchange's previous close NOT adjusted (as in real NSE files)."""
    dates = pd.bdate_range(start, periods=len(closes))
    rows, prev = [], (prev_first if prev_first is not None else closes[0])
    for k, (d, c) in enumerate(zip(dates, closes)):
        rows.append((d, symbol, (isins[k] if isins else isin), c, prev))
        prev = c
    return rows


def _calm(level, n, seed=0, vol=0.01):
    rng = np.random.default_rng(seed)
    return list(level * np.cumprod(1 + rng.normal(0, vol, n)))


def _ca(rows):
    df = pd.DataFrame(rows, columns=["symbol", "isin", "ex_date", "subject"])
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    df["face_value"] = 10.0
    df["series"] = "EQ"
    return df


def _run(daily, ca, infer=True):
    rets = path_returns(daily)
    rets, links = link_symbol_changes(rets, changes=None, infer=True)
    aliases = dict(zip(links["old_sid"], links["new_sid"])) if len(links) else {}
    ev = corporate_events(ca, rets, aliases=aliases)
    rets, log = apply_corporate_actions(rets, ev)
    inferred = pd.DataFrame()
    if infer:
        rets, inferred = infer_unrecorded_splits(rets)
    return rets.set_index(["sid", "date"])["ret"], log, inferred, links


def _day(g, sid, d):
    return g[(sid, pd.Timestamp(d))]


# ----------------------------------------------------------------------------- parser
def test_parser_abbreviated_and_nonequity():
    f = lambda s: {e["type"]: e for e in parse_subject(s, 10.0)}
    assert np.isclose(f("Fv Splt Frm Rs 10 To Re 1")["split"]["factor"], 0.1)
    e = f("Fv Spl-Rs10tors2/Bon-1:1")
    assert np.isclose(e["split"]["factor"], 0.2) and np.isclose(e["bonus"]["factor"], 0.5)
    e = f("Agm/Div-20%/Fv Rs10tors2 Purpose Revised")
    assert np.isclose(e["dividend"]["amount"], 2.0) and np.isclose(e["split"]["factor"], 0.2)
    assert np.isclose(f("Div-Rs.5.50 Pr Sh/Bon 5:1purpose Revised")["bonus"]["factor"], 1 / 6)
    for s in ["Bonus Preference Shares 21:1", "Scheme Of Arrangement - Bonus Debentures 6:1",
              "Scheme Of Arrangement - Bonus Ncrps 4:1", "Scheme Of Arrangement - Bonus Debentures 1:1"]:
        types = set(f(s))
        assert types == {"bonus_nonequity"}, (s, types)
    assert np.isclose(f("Bonus Preference Shares 21:1 Of Re 1 Each")["bonus_nonequity"]["amount"], 21.0)
    assert set(f("Demerger")) == {"scheme"}


# ----------------------------------------------------------------------------- cause A
def test_zeel_preference_bonus_no_price_factor():
    """ZEEL, 3 March 2014: 'Bonus Preference Shares 21:1'; the share price did not move."""
    closes = _calm(265, 10, 1) + [268.70, 267.30, 270.10] + _calm(272, 10, 2)
    rows = _path("ZEEL", "INE256A01028", "2014-02-14", closes)
    exd = pd.bdate_range("2014-02-14", periods=len(closes))[11]
    g, log, inf, _ = _run(_daily(rows), _ca([("ZEEL", "INE256A01028", exd, "Bonus Preference Shares 21:1")]))
    assert np.isclose(_day(g, "INE256A01028", exd), 267.30 / 268.70 - 1)       # about -0.5%, not +2,089%
    assert log["action"].iloc[0].startswith("non-equity bonus")
    assert g.abs().max() < 0.1 and len(inf) == 0


def test_dr_reddys_bonus_debentures_not_a_demerger():
    closes = _calm(1580, 10, 3) + [1570.0, 1526.65] + _calm(1530, 10, 4)
    rows = _path("DRREDDY", "INE089A01023", "2011-03-01", closes)
    exd = pd.bdate_range("2011-03-01", periods=len(closes))[11]
    g, log, _, _ = _run(_daily(rows), _ca([("DRREDDY", "INE089A01023", exd,
                                            "Scheme Of Arrangement - Bonus Debentures 6:1")]))
    assert np.isclose(_day(g, "INE089A01023", exd), 1526.65 / 1570.0 - 1)
    assert not log["action"].str.startswith("scheme").any()


# ----------------------------------------------------------------------------- cause B
def test_jsw_abbreviated_split_applied():
    """JSW Steel, 4 January 2017: 'Fv Splt Frm Rs 10 To Re 1', exchange did not adjust."""
    closes = _calm(1640, 10, 5) + [1646.0, 163.05] + _calm(164, 10, 6)
    rows = _path("JSWSTEEL", "INE019A01020", "2016-12-20", closes)
    exd = pd.bdate_range("2016-12-20", periods=len(closes))[11]
    g, log, inf, _ = _run(_daily(rows), _ca([("JSWSTEEL", "INE019A01020", exd, "Fv Splt Frm Rs 10 To Re 1")]))
    assert np.isclose(_day(g, "INE019A01020", exd), 163.05 / (1646.0 * 0.1) - 1)
    assert log["action"].iloc[0] == "factor corrected" and len(inf) == 0


def test_tata_motors_missing_from_feed_is_inferred():
    """Tata Motors, 12 September 2011: 1:5 split, no feed record; day move about -4%."""
    closes = _calm(760, 12, 7) + [765.0, 146.35] + _calm(147, 12, 8)
    rows = _path("TATAMOTORS", "INE155A01022", "2011-08-25", closes)
    exd = pd.bdate_range("2011-08-25", periods=len(closes))[13]
    g, log, inf, _ = _run(_daily(rows), _ca([]))
    assert len(inf) == 1 and inf["ratio"].iloc[0] == 5.0
    assert np.isclose(_day(g, "INE155A01022", exd), 146.35 / 765.0 * 5 - 1)


def test_ex_date_a_few_days_off():
    """Feed ex-date two trading days before the actual price jump: the jump day is used."""
    closes = _calm(500, 10, 9) + [502.0, 505.0, 503.0, 101.0] + _calm(101, 10, 10)
    rows = _path("XYZ", "INE000X01010", "2015-01-01", closes)
    dates = pd.bdate_range("2015-01-01", periods=len(closes))
    g, log, _, _ = _run(_daily(rows), _ca([("XYZ", "INE000X01010", dates[11], "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share")]))
    assert log["action"].iloc[0] == "factor corrected" and log["day_offset"].iloc[0] == 2
    assert np.isclose(_day(g, "INE000X01010", dates[13]), 101.0 / (503.0 * 0.2) - 1)
    assert abs(_day(g, "INE000X01010", dates[11])) < 0.02


# ----------------------------------------------------------------------------- cause C and ISIN change
def test_split_with_isin_change_is_linked_and_adjusted():
    """Nestle India, 5 January 2024: 1:10 split; the ISIN changed, symbol kept."""
    n0, n1 = 12, 12
    closes = _calm(27000, n0, 11) + [27120.0, 2666.4] + _calm(2670, n1, 12)
    isins = ["INE239A01016"] * (n0 + 1) + ["INE239A01024"] * (n1 + 1)
    rows = _path("NESTLEIND", None, "2023-12-15", closes, isins=isins)
    exd = pd.bdate_range("2023-12-15", periods=len(closes))[n0 + 1]
    g, log, inf, links = _run(_daily(rows), _ca([("NESTLEIND", "INE239A01024", exd,
        "Face Value Split (Sub-Division) - From Rs10/- Per Share To Re 1/- Per Share")]))
    assert len(links) == 1 and links["source"].iloc[0] == "ISIN change, same symbol"
    sid = links["new_sid"].iloc[0]
    assert np.isclose(_day(g, sid, exd), 2666.4 / 2712.0 - 1)
    assert log["action"].iloc[0] == "factor corrected" and len(inf) == 0
    assert g.index.get_level_values(0).nunique() == 1           # one continuous security


def test_feed_isin_is_old_isin_after_link():
    """The feed carries the pre-split ISIN; matching goes through the alias map."""
    closes = _calm(1000, 10, 13) + [1010.0, 505.0] + _calm(505, 10, 14)
    isins = ["INE111A01011"] * 11 + ["INE111A01029"] * 11
    rows = _path("HDFCX", None, "2019-09-02", closes, isins=isins)
    exd = pd.bdate_range("2019-09-02", periods=len(closes))[11]
    g, log, _, links = _run(_daily(rows), _ca([("HDFCX", "INE111A01011", exd, "Bonus 1:1")]))
    sid = links["new_sid"].iloc[0]
    assert np.isclose(_day(g, sid, exd), 505.0 / 505.0 - 1)
    assert log["action"].iloc[0] == "factor corrected"


# ----------------------------------------------------------------------------- demerger and genuine moves
def test_demerger_neutralised_when_stock_continues():
    closes = _calm(400, 10, 15) + [402.0, 300.0] + _calm(300, 10, 16)
    rows = _path("CROMPGREAV", "INE067A01029", "2016-03-01", closes)
    exd = pd.bdate_range("2016-03-01", periods=len(closes))[11]
    g, log, inf, _ = _run(_daily(rows), _ca([("CROMPGREAV", "INE067A01029", exd, "Scheme Of Arrangement")]))
    assert _day(g, "INE067A01029", exd) == 0.0
    assert log["action"].iloc[0] == "scheme: ex-date return set to 0" and len(inf) == 0


def test_merger_exit_not_neutralised():
    closes = _calm(400, 10, 17) + [402.0, 300.0]
    rows = _path("ABIRLANUVO", "INE069A01017", "2016-01-01", closes)
    exd = pd.bdate_range("2016-01-01", periods=len(closes))[11]
    g, log, _, _ = _run(_daily(rows), _ca([("ABIRLANUVO", "INE069A01017", exd, "Scheme Of Amalgamation")]))
    assert np.isclose(_day(g, "INE069A01017", exd), 300.0 / 402.0 - 1)


def test_genuine_crash_not_treated_as_split():
    """Satyam, 7 January 2009: -77.5% with turbulence afterwards; must stay as it is."""
    after = [40.25, 23.5, 21.0, 30.0, 25.0, 33.0, 28.0, 36.0, 30.0, 40.0]
    closes = _calm(180, 12, 18) + [178.9] + after
    rows = _path("SATYAMCOMP", "INE275A01028", "2008-12-20", closes)
    g, _, inf, _ = _run(_daily(rows), _ca([]))
    assert len(inf) == 0
    assert np.isclose(g.min(), 40.25 / 178.9 - 1)


def test_genuine_50pct_fall_with_turbulence_not_inferred():
    closes = _calm(100, 12, 19) + [100.0, 44.0, 60.0, 38.0, 52.0, 35.0, 49.0, 33.0]
    rows = _path("YESX", "INE528G01019", "2020-02-20", closes)
    _, _, inf, _ = _run(_daily(rows), _ca([]))
    assert len(inf) == 0


def test_verified_when_exchange_adjusted():
    """If the previous close is adjusted by the exchange, nothing is changed."""
    closes = _calm(200, 10, 20) + [200.0, 101.0] + _calm(101, 10, 21)
    rows = _path("AAA", "INE000A01010", "2020-01-01", closes)
    rows[11] = (rows[11][0], "AAA", "INE000A01010", 101.0, 100.0)    # exchange adjusted 200 -> 100
    exd = pd.bdate_range("2020-01-01", periods=len(closes))[11]
    g, log, inf, _ = _run(_daily(rows), _ca([("AAA", "INE000A01010", exd, "Bonus 1:1")]))
    assert log["action"].iloc[0] == "factor verified"
    assert np.isclose(_day(g, "INE000A01010", exd), 0.01) and len(inf) == 0



def test_nonequity_bonus_with_implausible_exchange_adjustment():
    """v3 guard: if the exchange cut the previous close as if 21 new equity shares were issued,
    the non-equity bonus must not turn that into a +2,000% return."""
    closes = _calm(265, 10, 1) + [268.70, 267.30, 270.10] + _calm(272, 10, 2)
    rows = _path("ZEEL", "INE256A01028", "2014-02-14", closes)
    exd = pd.bdate_range("2014-02-14", periods=len(closes))[11]
    rows = [(d, s, i, c, (pc / 22.0 if pd.Timestamp(d) == exd else pc)) for d, s, i, c, pc in rows]
    g, log, inf, _ = _run(_daily(rows), _ca([("ZEEL", "INE256A01028", exd, "Bonus Preference Shares 21:1")]))
    assert np.isclose(_day(g, "INE256A01028", exd), 267.30 / 268.70 - 1)
    assert log["action"].iloc[0] == "non-equity bonus: implausible exchange adjustment ignored"
    assert g.abs().max() < 0.1


def test_nonequity_bonus_plausible_exchange_adjustment_kept():
    """A previous close reduced by the value distributed (about 8%) is a genuine adjustment and is kept."""
    closes = _calm(265, 10, 1) + [268.70, 247.30, 249.10] + _calm(250, 10, 2)
    rows = _path("ZEEL", "INE256A01028", "2014-02-14", closes)
    exd = pd.bdate_range("2014-02-14", periods=len(closes))[11]
    rows = [(d, s, i, c, (pc - 21.0 if pd.Timestamp(d) == exd else pc)) for d, s, i, c, pc in rows]
    g, log, inf, _ = _run(_daily(rows), _ca([("ZEEL", "INE256A01028", exd, "Bonus Preference Shares 21:1")]))
    assert np.isclose(_day(g, "INE256A01028", exd), 247.30 / (268.70 - 21.0) - 1)
    assert log["action"].iloc[0] == "non-equity bonus: no price factor"

if __name__ == "__main__":
    import inspect
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            fn(); print("ok", name)
