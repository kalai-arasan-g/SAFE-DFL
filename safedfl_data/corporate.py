"""Corporate actions: download, parse, and apply to daily returns (methodology Section 3.3).

Source: NSE corporate-actions data, either from the website's JSON service (downloaded here
year by year) or from CSV files saved manually from the NSE "Corporate Actions" page into the
same folder. Both are read by load_corporate_actions.

How actions enter returns (version 2, December 2026)
  The previous close in the NSE bhavcopy is normally NOT adjusted for splits and bonuses, so the
  adjustment has to come from the actions themselves, and it must be checked against prices:
  * Split, bonus, consolidation: the expected price factor f is applied on the trading day near
    the ex-date (3 days before to 5 days after) where the raw price move is closest to f, and
    only if applying f brings that day's return closer to zero and within +/-40%. If the price
    did not move (the exchange already adjusted, or the action did not affect the share price),
    nothing is applied.
  * Bonus preference shares, bonus debentures and NCRPS are not equity bonuses: no price factor;
    their face value is added as a distribution when the text gives it. (v3) If the text gives no
    value and the exchange's previous close implies a move beyond +/-40%, that adjustment is ignored.
  * Demergers and schemes of arrangement: if the share falls by more than 15% around the ex-date
    and keeps trading, the ex-date return is set to 0 (the value of the distributed shares is not
    in free data; this neutral treatment is recorded in the log).
  * Cash dividend: (close + dividend) / previous close - 1 on the first trading day on or after
    the ex-date.
  * Splits and bonuses missing from the feed are inferred from prices by infer_unrecorded_splits.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CA_API = ("https://www.nseindia.com/api/corporates-corporateActions?index=equities"
          "&from_date={f}&to_date={t}")
NSE_HOME = "https://www.nseindia.com/"
CA_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": CA_PAGE,
}


# ----------------------------------------------------------------------------- download
def nse_session():
    """A requests session with the cookies NSE's web services expect (set by visiting pages)."""
    import requests
    s = requests.Session()
    s.headers.update(BROWSER_HEADERS)
    for url in (NSE_HOME, CA_PAGE):
        try:
            s.get(url, timeout=30)
        except Exception:
            pass
    return s


def _quarters(y: int):
    for q in range(4):
        start = date(y, 3 * q + 1, 1)
        end = date(y + 1, 1, 1) - timedelta(days=1) if q == 3 else date(y, 3 * q + 4, 1) - timedelta(days=1)
        yield start, end


def download_corporate_actions(years, out_dir: Path, session=None, pause: float = 2.0, log=print) -> dict:
    """Download NSE corporate actions year by year (quarter by quarter) into ca_YYYY.json.

    Years already saved are skipped. Returns {year: number of records | 'cached' | error}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or nse_session()
    status = {}
    for y in years:
        path = out_dir / f"ca_{y}.json"
        if path.exists():
            status[y] = "cached"
            continue
        records, err = [], None
        for f, t in _quarters(y):
            url = CA_API.format(f=f.strftime("%d-%m-%Y"), t=t.strftime("%d-%m-%Y"))
            for attempt in range(2):
                try:
                    r = session.get(url, timeout=60)
                except Exception as exc:
                    r, err = None, repr(exc)[:80]
                if r is not None and r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        err = "response is not JSON"
                        break
                    records += data if isinstance(data, list) else data.get("data", [])
                    err = None
                    break
                if r is not None:
                    err = f"HTTP {r.status_code}"
                session = nse_session()              # cookies may have expired: refresh once
            if err:
                break
            time.sleep(pause)
        if err:
            status[y] = err
        else:
            path.write_text(json.dumps(records))
            status[y] = len(records)
        log(f"{y}: {status[y]}")
    return status


# ----------------------------------------------------------------------------- load
def _ns(x):
    """Datetimes at one resolution: parquet files and CSV parsing can give ns, us or ms,
    and pandas refuses to merge on dates of different resolutions."""
    return pd.to_datetime(x).astype("datetime64[ns]")


def _norm(c: str) -> str:
    return re.sub(r"[^a-z]", "", str(c).lower())


_FIELDS = {"symbol": {"symbol"}, "series": {"series"}, "isin": {"isin"},
           "subject": {"subject", "purpose"}, "ex_date": {"exdate", "exdt"},
           "face_value": {"faceval", "facevalue"}}


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for c in df.columns:
        n = _norm(c)
        for k, names in _FIELDS.items():
            if n in names and k not in cols.values():
                cols[c] = k
    out = df.rename(columns=cols)
    for k in _FIELDS:
        if k not in out.columns:
            out[k] = pd.NA
    out = out[list(_FIELDS)].copy()
    for c in ["symbol", "series", "isin", "subject"]:
        out[c] = out[c].astype("string").str.strip()
    out["face_value"] = pd.to_numeric(out["face_value"], errors="coerce")
    raw = out["ex_date"].astype("string").str.strip()
    ex = pd.to_datetime(raw, format="%d-%b-%Y", errors="coerce")
    ex = ex.fillna(pd.to_datetime(raw, format="mixed", dayfirst=True, errors="coerce"))
    out["ex_date"] = _ns(ex)
    return out


def load_corporate_actions(ca_dir: Path) -> pd.DataFrame:
    """Read all ca_*.json (downloaded) and *.csv (saved manually) files in ca_dir."""
    frames = []
    for p in sorted(Path(ca_dir).glob("*.json")):
        recs = json.loads(p.read_text())
        if recs:
            frames.append(_standardise(pd.DataFrame(recs)))
    for p in sorted(Path(ca_dir).glob("*.csv")):
        frames.append(_standardise(pd.read_csv(p, dtype=str)))
    if not frames:
        return _standardise(pd.DataFrame(columns=["symbol"]))
    ca = pd.concat(frames, ignore_index=True)
    ca = ca.dropna(subset=["symbol", "subject", "ex_date"])
    return ca.drop_duplicates(["symbol", "ex_date", "subject"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- parse
_NUM = r"(\d+(?:\.\d+)?)"
_CUR = r"(?:rs|re|inr|₹)\.?[\s\-:/]*"
_NONEQUITY = r"(preference|\bpref\b|debenture|ncrps|\bncd|\bbonds?\b|redeemable)"
_FV = (r"(?:\bfv\b|face\s*value|split|splt|\bspl\b|sub[\s\-]*division|consolidation)[^0-9]{0,40}?"
       r"(?:rs|re)\.?\s*" + _NUM + r"\s*(?:/-)?\s*(?:per\s*share)?\s*to\s*(?:rs|re)\.?\s*" + _NUM)


def parse_subject(subject: str, face_value: float | None = None) -> list[dict]:
    """Turn an NSE corporate-action description into events.

    Returns a list of {type, amount, factor}:
      dividend (amount per share, rupees), bonus/split/consolidation (price factor),
      bonus_nonequity (bonus preference shares / debentures / NCRPS: amount if the text gives it),
      rights, scheme (merger, amalgamation, demerger, arrangement), other.
    Reads both the full NSE wording ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To
    Re 1/- Per Share", "Bonus 1:1") and the abbreviated older wording ("Fv Spl-Rs10tors2/Bon-1:1",
    "Fv Splt Frm Rs 10 To Re 1", "Bon 5:1").
    """
    s = str(subject).lower().replace(",", " ")
    events = []
    # dividends: stop at "/" so that "Div-20%/Fv Rs10tors2" does not read the face value as a dividend
    for m in re.finditer(r"div(?:idend)?\b[^;/|]{0,40}?" + _CUR + _NUM, s):
        events.append({"type": "dividend", "amount": float(m.group(1)), "factor": np.nan})
    if not any(e["type"] == "dividend" for e in events) and "div" in s:
        for m in re.finditer(r"div(?:idend)?\b[^;/|]{0,40}?" + _NUM + r"\s*%", s):
            if face_value and face_value > 0:
                events.append({"type": "dividend", "amount": float(m.group(1)) / 100.0 * face_value,
                               "factor": np.nan})
    nonequity = re.search(r"\bbon(?:us)?\b[^/;|]{0,40}?" + _NONEQUITY, s) or \
        (re.search(_NONEQUITY, s) and re.search(r"\bbon(?:us)?\b", s))
    m = re.search(r"\bbon(?:us)?\b[^0-9/;|]{0,40}?(\d+)\s*:\s*(\d+)", s)
    if nonequity:
        amount = np.nan
        if m:
            fv = re.search(r"(?:of|fv|face\s*value)\s*(?:rs|re)\.?\s*" + _NUM, s)
            if fv:
                amount = float(m.group(1)) / float(m.group(2)) * float(fv.group(1))
        events.append({"type": "bonus_nonequity", "amount": amount, "factor": np.nan})
    elif m:
        a, b = float(m.group(1)), float(m.group(2))
        if a > 0 and b > 0:
            events.append({"type": "bonus", "amount": np.nan, "factor": b / (a + b)})
    m = re.search(_FV, s)
    if m:
        old, new = float(m.group(1)), float(m.group(2))
        if old > 0 and new > 0 and old != new:
            kind = "consolidation" if new > old else "split"
            events.append({"type": kind, "amount": np.nan, "factor": new / old})
    if re.search(r"\bright", s):
        events.append({"type": "rights", "amount": np.nan, "factor": np.nan})
    if not nonequity and re.search(r"amalgamation|merger|scheme of arrangement|demerger|arrangement", s):
        events.append({"type": "scheme", "amount": np.nan, "factor": np.nan})
    if not events:
        events.append({"type": "other", "amount": np.nan, "factor": np.nan})
    return events


def corporate_events(ca: pd.DataFrame, rets: pd.DataFrame, aliases: dict | None = None,
                     window_days: int = 10) -> pd.DataFrame:
    """Parse all actions and attach the security id used in the return table.

    Matching uses both the action's ISIN and its symbol. An ISIN is first mapped through
    `aliases` (old id -> merged id, e.g. from link_symbol_changes when a split changed the ISIN).
    Of the candidate ids, the one that trades within `window_days` of the ex-date is used; the
    ISIN match is preferred when both trade.
    """
    rows = []
    for r in ca.itertuples(index=False):
        for e in parse_subject(r.subject, r.face_value):
            rows.append({"symbol": r.symbol, "isin": r.isin, "ex_date": r.ex_date,
                         "subject": r.subject, **e})
    ev = pd.DataFrame(rows, columns=["symbol", "isin", "ex_date", "subject", "type", "amount", "factor"])
    if ev.empty:
        ev["sid"] = pd.Series(dtype="string")
        return ev
    aliases = aliases or {}
    sids = set(rets["sid"].astype(str).unique())
    ev["symbol"] = ev["symbol"].astype(str)
    ev["ex_date"] = _ns(ev["ex_date"])
    isin = ev["isin"].astype("string")
    isin_sid = isin.map(lambda x: aliases.get(x, x) if isinstance(x, str) else pd.NA)
    isin_sid = isin_sid.where(isin_sid.isin(sids))
    # symbol -> sid at the closest trading date to the ex-date
    sym = (rets[["symbol", "date", "sid"]].dropna().astype({"symbol": str, "sid": str})
           .assign(date=lambda x: _ns(x["date"])).sort_values("date")
           .drop_duplicates(["symbol", "sid", "date"]))
    left = ev[["ex_date", "symbol"]].reset_index().sort_values("ex_date")
    right = sym.rename(columns={"date": "ex_date"}).sort_values("ex_date")
    tol = pd.Timedelta(days=window_days)
    m = pd.merge_asof(left, right, on="ex_date", by="symbol", direction="forward", tolerance=tol)
    m2 = pd.merge_asof(left, right, on="ex_date", by="symbol", direction="backward", tolerance=tol)
    sym_sid = m.set_index("index")["sid"].fillna(m2.set_index("index")["sid"]).reindex(ev.index)
    # does the ISIN-matched id trade near the ex-date?
    trades = sym.groupby("sid")["date"].apply(lambda x: x.to_numpy())
    def near(sid, d):
        if not isinstance(sid, str) or sid not in trades.index:
            return False
        t = trades[sid]
        return bool(np.any(np.abs(t - np.datetime64(d)) <= np.timedelta64(window_days, "D")))
    isin_ok = pd.Series([near(a, d) for a, d in zip(isin_sid, ev["ex_date"])], index=ev.index)
    ev["sid"] = np.where(isin_ok, isin_sid, sym_sid.where(sym_sid.notna(), isin_sid))
    ev["sid"] = ev["sid"].astype("string")
    return ev


# ----------------------------------------------------------------------------- apply
FACTOR_TYPES = ("bonus", "split", "consolidation")
MAX_ADJUSTED_MOVE = np.log(1.4)        # after applying a factor the day's return must be within +/-40%
DEMERGER_DROP = 0.85                   # a scheme ex-date with a fall below this is neutralised


def apply_corporate_actions(rets: pd.DataFrame, events: pd.DataFrame, tol: float = 0.01,
                            adj_tol: float = 0.0005, before: int = 3, after: int = 5,
                            min_days_after: int = 5):
    """Add dividends and apply price-verified split/bonus factors. Returns (rets, log).

    The log has one row per (security, ex-date) group of actions, with what was found and done:
      factor verified           the price shows no jump and the exchange's previous close already
                                carries the factor (no change needed)
      factor corrected          the factor was applied on the day where the price jump matches it
      factor not applied: price did not move   the action did not affect the share price
      factor not applied: no matching price move   no day in the window matches the factor
      dividend added            cash dividend added on the first trading day on/after the ex-date
      non-equity bonus          bonus preference shares / debentures / NCRPS (no price factor;
                                face value added as a distribution when known)
      scheme: ex-date return set to 0   demerger / arrangement with a large fall, stock continues
    """
    r = rets.sort_values(["sid", "date"]).reset_index(drop=True)
    r["sid"] = r["sid"].astype(str)
    r["close_lag"] = r.groupby("sid")["close"].shift(1)
    r["implied"] = r["adj_factor"] if "adj_factor" in r.columns else r["prev_close"] / r["close_lag"]
    r["ca_flag"] = ""
    ev = events.dropna(subset=["sid", "ex_date"]).astype({"sid": str})
    ev = ev[ev["type"].isin(["dividend", "bonus_nonequity", "scheme", *FACTOR_TYPES])]
    if ev.empty:
        return r.drop(columns=["close_lag"]), pd.DataFrame()
    ev = ev.assign(div=np.where(ev["type"].isin(["dividend", "bonus_nonequity"]), ev["amount"].fillna(0.0), 0.0),
                   fac=np.where(ev["type"].isin(FACTOR_TYPES), ev["factor"], 1.0))
    agg = (ev.groupby(["sid", "ex_date"])
             .agg(div=("div", "sum"), fac=("fac", "prod"),
                  types=("type", lambda x: "+".join(sorted(set(x)))))
             .reset_index())
    # first trading day on or after the ex-date (within 10 days)
    rows = r[["sid", "date"]].reset_index().sort_values("date")
    rows["date"] = _ns(rows["date"])
    agg["ex_date"] = _ns(agg["ex_date"])
    hit = pd.merge_asof(agg.sort_values("ex_date"), rows.rename(columns={"date": "trade_date"}),
                        left_on="ex_date", right_on="trade_date", by="sid", direction="forward",
                        tolerance=pd.Timedelta(days=10))
    hit = hit.dropna(subset=["index"]).astype({"index": int})
    # one group per first trading day (actions with nearby ex-dates are combined)
    hit = (hit.groupby("index").agg(div=("div", "sum"), fac=("fac", "prod"), types=("types", "+".join),
                                    ex_date=("ex_date", "first"), sid=("sid", "first")).reset_index())
    sid_arr = r["sid"].to_numpy()
    n = len(r)
    ret = r["ret"].to_numpy(dtype=float).copy()
    close = r["close"].to_numpy(dtype=float)
    lag = r["close_lag"].to_numpy(dtype=float)
    implied = r["implied"].to_numpy(dtype=float)
    flag = r["ca_flag"].to_numpy(dtype=object)
    log = []
    for h in hit.itertuples(index=False):
        i0 = int(h.index)
        fac, div, types = float(h.fac), float(h.div), str(h.types)
        has_fac = abs(fac - 1.0) > 1e-9
        rec = {"sid": sid_arr[i0], "date": r.at[i0, "date"], "ex_date": h.ex_date, "types": types,
               "dividend": div, "expected_factor": fac, "implied_factor": implied[i0],
               "dividend_in_prev_close": (not has_fac) and abs(implied[i0] - 1.0) > adj_tol,
               "day_offset": 0, "raw_move": 1.0 + ret[i0] if np.isfinite(ret[i0]) else np.nan,
               "action": "", "ret": np.nan}
        if not (lag[i0] > 0):
            rec["action"] = "no previous close: unchanged"
            log.append(rec); continue
        target = i0
        if has_fac:
            lo, hi = max(i0 - before, 0), min(i0 + after, n - 1)
            idx = [k for k in range(lo, hi + 1) if sid_arr[k] == sid_arr[i0] and lag[k] > 0 and np.isfinite(ret[k])]
            g = np.array([1.0 + ret[k] for k in idx])
            with np.errstate(divide="ignore", invalid="ignore"):
                fit = np.abs(np.log(g / fac))
            best = int(np.nanargmin(fit)) if len(idx) else None
            if best is not None and fit[best] < abs(np.log(g[best])) and fit[best] <= MAX_ADJUSTED_MOVE:
                target = idx[best]
                gt = 1.0 + ret[target]
                ret[target] = gt / fac - 1.0 + (div / (lag[target] * implied[target] * fac) if target == i0 else 0.0)
                rec.update(action="factor corrected", day_offset=target - i0, raw_move=gt,
                           date=r.at[target, "date"])
                if target != i0 and div:
                    ret[i0] = (close[i0] + div) / lag[i0] - 1.0
            elif abs(implied[i0] / fac - 1.0) <= tol:
                rec["action"] = "factor verified"
                if div:
                    ret[i0] = (close[i0] + div) / (lag[i0] * implied[i0]) - 1.0
            elif abs(np.log(1.0 + ret[i0])) <= MAX_ADJUSTED_MOVE:
                rec["action"] = "factor not applied: price did not move"
                if div:
                    ret[i0] = (close[i0] + div) / lag[i0] - 1.0
            else:
                rec["action"] = "factor not applied: no matching price move"
            flag[target] = rec["action"]
        elif "scheme" in types and "bonus_nonequity" not in types:
            lo, hi = i0, min(i0 + 3, n - 1)
            idx = [k for k in range(lo, hi + 1) if sid_arr[k] == sid_arr[i0] and np.isfinite(ret[k])]
            k = min(idx, key=lambda q: ret[q]) if idx else i0
            n_after = sum(1 for q in range(k + 1, min(k + 1 + min_days_after, n)) if sid_arr[q] == sid_arr[i0])
            if 1.0 + ret[k] < DEMERGER_DROP and n_after >= min_days_after:
                rec.update(action="scheme: ex-date return set to 0", day_offset=k - i0,
                           raw_move=1.0 + ret[k], date=r.at[k, "date"])
                ret[k] = 0.0 + (div / lag[k] if k == i0 else 0.0)
                flag[k] = rec["action"]
            elif div:
                ret[i0] = (close[i0] + div) / lag[i0] - 1.0
                rec["action"] = "dividend added"; flag[i0] = rec["action"]
            else:
                rec["action"] = "scheme: no large move"
        elif "bonus_nonequity" in types:
            if div:
                ret[i0] = (close[i0] + div) / lag[i0] - 1.0
                rec["action"] = "non-equity bonus: distribution added"
            else:
                r_ex = close[i0] / (lag[i0] * implied[i0]) - 1.0
                if np.isfinite(r_ex) and abs(np.log1p(r_ex)) <= MAX_ADJUSTED_MOVE:
                    ret[i0] = r_ex
                    rec["action"] = "non-equity bonus: no price factor"
                else:
                    # v3 guard: an exchange adjustment that implies a move beyond +/-40% (e.g. a previous close
                    # cut as if the bonus were 21 new equity shares) is not used for a non-equity bonus
                    ret[i0] = close[i0] / lag[i0] - 1.0
                    rec["action"] = "non-equity bonus: implausible exchange adjustment ignored"
            flag[i0] = rec["action"]
        else:
            ret[i0] = (close[i0] + div) / lag[i0] - 1.0
            rec["action"] = "dividend added"; flag[i0] = rec["action"]
        rec["ret"] = ret[target] if has_fac else ret[i0]
        log.append(rec)
    r["ret"] = ret
    r["ca_flag"] = flag
    log = pd.DataFrame(log, columns=["sid", "date", "ex_date", "types", "dividend", "expected_factor",
                                     "implied_factor", "dividend_in_prev_close", "day_offset", "raw_move",
                                     "action", "ret"])
    return r.drop(columns=["close_lag"]), log


SPLIT_RATIOS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 20.0, 25.0, 50.0)
CONSOLIDATION_RATIOS = (2.0, 5.0, 10.0)


def infer_unrecorded_splits(rets: pd.DataFrame, tol: float = 0.10, calm: float = 0.06,
                            window: int = 5, tol_consolidation: float = 0.03) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find splits, bonuses and consolidations that are missing from the action feed.

    A day qualifies when (i) it is not already handled by an action, (ii) the day's gross return
    1 + r lies within `tol` of 1/k for a standard ratio k (or of k for a consolidation), and
    (iii) the stock is calm around it: the median absolute daily return over the `window` trading
    days before and after is below `calm`. The return is then rescaled by k. Genuine crashes
    rarely land within 3% of an exact ratio on a calm stock; every inferred case is logged so that
    it can be checked by hand.
    """
    r = rets.sort_values(["sid", "date"]).reset_index(drop=True)
    flag = r["ca_flag"] if "ca_flag" in r.columns else pd.Series("", index=r.index)
    g = 1.0 + r["ret"]
    prev_same = r["sid"].shift(1) == r["sid"]
    cand = (flag.fillna("") == "") & prev_same & ((g < 0.65) | (g > 1.9)) & g.notna()
    if not cand.any():
        r["ca_flag"] = flag
        return r, pd.DataFrame(columns=["sid", "date", "symbol", "raw_move", "ratio", "kind", "ret"])
    absr = r["ret"].abs()
    grp = r.groupby("sid")["ret"]
    before = grp.transform(lambda x: x.abs().shift(1).rolling(window, min_periods=2).median())
    after = grp.transform(lambda x: x.abs()[::-1].shift(1).rolling(window, min_periods=2).median()[::-1])
    out = []
    ret = r["ret"].to_numpy(dtype=float).copy()
    fl = flag.fillna("").to_numpy(dtype=object)
    for i in np.flatnonzero(cand.to_numpy()):
        gi = g.iat[i]
        if not (before.iat[i] < calm and after.iat[i] < calm):
            continue
        hit = None
        if gi < 0.65:
            k = min(SPLIT_RATIOS, key=lambda q: abs(gi * q - 1.0))
            if abs(gi * k - 1.0) <= tol:
                hit = (k, "split/bonus")
        else:
            k = min(CONSOLIDATION_RATIOS, key=lambda q: abs(gi / q - 1.0))
            if abs(gi / k - 1.0) <= tol_consolidation:
                hit = (1.0 / k, "consolidation")
        if hit is None:
            continue
        k, kind = hit
        ret[i] = gi * k - 1.0
        fl[i] = f"inferred {kind} ({k:g})"
        out.append({"sid": r.at[i, "sid"], "date": r.at[i, "date"], "symbol": r.at[i, "symbol"],
                    "raw_move": gi, "ratio": k, "kind": kind, "ret": ret[i]})
    r["ret"] = ret
    r["ca_flag"] = fl
    return r, pd.DataFrame(out, columns=["sid", "date", "symbol", "raw_move", "ratio", "kind", "ret"])


def unexplained_adjustments(rets: pd.DataFrame, adj_tol: float = 0.0005) -> pd.DataFrame:
    """Days where the exchange adjusted the previous close but no action was applied."""
    r = rets.sort_values(["sid", "date"])
    lag = r.groupby("sid")["close"].shift(1)
    implied = r["adj_factor"] if "adj_factor" in r.columns else r["prev_close"] / lag
    mask = (np.abs(implied - 1.0) > adj_tol) & (r["ca_flag"].fillna("") == "") & lag.notna()
    out = r.loc[mask, ["sid", "symbol", "date", "close", "prev_close"]].copy()
    out["implied_factor"] = implied[mask]
    return out
