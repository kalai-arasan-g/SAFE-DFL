"""Symbol changes, suspensions, delistings and delisting returns (methodology Sections 3.2-3.3).

Free sources used
  * NSE list of currently listed equities (EQUITY_L.csv) - a stock that stopped trading and is
    not on this list has left the exchange.
  * NSE symbol-change file (symbolchange.csv) - links a company's old and new symbols.
  * NSE corporate actions - mergers, amalgamations and schemes of arrangement.
  * Optional manual files in data/manual/: delisting_overrides.csv (hand-collected exit
    prices or reasons) and delisted.csv (an exchange list of delisted companies, if obtained).

Exit classification (when no override exists)
  * merger      - a scheme/merger/amalgamation action in the year before the last trade: 0%
  * compulsory  - in its last three months the stock traded mostly in the trade-for-trade
                  (BE/BZ) series or on fewer than half of trading days: -30% (methodology default)
  * other       - stopped trading while trading normally (typically voluntary delisting or a
                  merger not found in the actions data): 0%
Exit returns are applied in the month after the last trade, relative to the last close.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_URLS = {
    "EQUITY_L.csv": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "symbolchange.csv": "https://nsearchives.nseindia.com/content/equities/symbolchange.csv",
}
DEFAULT_RETURNS = {"merger": 0.0, "compulsory": -0.30, "other": 0.0}


def download_reference_files(out_dir: Path, session=None, log=print) -> dict:
    import requests
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", "Mozilla/5.0 (research data download)")
    status = {}
    for name, url in REFERENCE_URLS.items():
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 100:
                (out_dir / name).write_bytes(r.content)
                status[name] = f"ok ({len(r.content):,} bytes)"
            else:
                status[name] = f"HTTP {r.status_code}"
        except Exception as exc:
            status[name] = repr(exc)[:100]
        log(f"{name}: {status[name]}")
    return status


def _read_csv_flexible(path: Path) -> pd.DataFrame:
    raw = Path(path).read_bytes().decode("latin-1")
    df = pd.read_csv(io.StringIO(raw), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda s: s.str.strip())


def load_listed(path: Path) -> tuple[set, set]:
    """Symbols and ISINs of currently listed equities."""
    df = _read_csv_flexible(path)
    sym = next(c for c in df.columns if re.sub(r"[^a-z]", "", c.lower()) == "symbol")
    isin_cols = [c for c in df.columns if "isin" in c.lower()]
    return set(df[sym].dropna()), set(df[isin_cols[0]].dropna()) if isin_cols else set()


def load_symbol_changes(path: Path) -> pd.DataFrame:
    """Columns: old, new, date. The file's columns are read by position after the company name
    if their names are not recognised (layout: name, old symbol, new symbol, date)."""
    df = _read_csv_flexible(path)
    norm = {c: re.sub(r"[^a-z]", "", c.lower()) for c in df.columns}
    old = next((c for c, n in norm.items() if "old" in n or n == "smkeysymbol"), None)
    new = next((c for c, n in norm.items() if "new" in n and "symbol" in n), None)
    dt = next((c for c, n in norm.items() if "date" in n or "applicable" in n), None)
    if not (old and new and dt):
        old, new, dt = df.columns[1], df.columns[2], df.columns[3]
    out = pd.DataFrame({"old": df[old], "new": df[new],
                        "date": pd.to_datetime(df[dt], format="mixed", dayfirst=True, errors="coerce")})
    return out.dropna().drop_duplicates().sort_values("date").reset_index(drop=True)


# ----------------------------------------------------------------------------- symbol links
def link_symbol_changes(rets: pd.DataFrame, changes: pd.DataFrame | None = None,
                        infer: bool = True, max_gap_days: int = 7, isin_changes: bool = True):
    """Merge securities that changed symbol before ISINs were in the files.

    Only symbol-based ids ('SYM:...') are linked: after ISINs appear, the ISIN already keeps a
    company's history together. Links come from the exchange's symbol-change file and, if
    infer=True, from exact price continuity: an old id stops trading and a new id starts
    within max_gap_days with a previous close equal to the old id's last close (unique matches only).
    If isin_changes=True, a security whose ISIN changed while it kept its symbol (common when a
    split or bonus changes the face value, e.g. NESTLEIND in January 2024) is also linked: the old
    id stops trading and an id with the same symbol starts within max_gap_days (unique matches).
    Returns (rets with merged ids, table of links).
    """
    first = rets.groupby("sid").agg(first_date=("date", "min"), first_symbol=("symbol", "first"),
                                    first_prev=("prev_close", "first"))
    last = rets.sort_values("date").groupby("sid").agg(last_date=("date", "max"),
                                                       last_symbol=("symbol", "last"),
                                                       last_close=("close", "last"))
    links = []
    if changes is not None and len(changes):
        sym_first = (rets.sort_values("date").drop_duplicates(["symbol", "sid"])
                     [["symbol", "sid", "date"]])
        for ch in changes.itertuples(index=False):
            old_sid = f"SYM:{ch.old}"
            if old_sid not in last.index:
                continue
            cand = sym_first[(sym_first["symbol"] == ch.new) & (sym_first["sid"] != old_sid)
                             & (sym_first["date"] >= ch.date - pd.Timedelta(days=max_gap_days))]
            if len(cand):
                links.append({"old_sid": old_sid, "new_sid": cand.iloc[0]["sid"], "source": "exchange file",
                              "date": ch.date})
    if infer:
        olds = last[last.index.str.startswith("SYM:")].reset_index()
        news = first.reset_index().rename(columns={"sid": "sid_new"})
        olds["key"] = olds["last_close"].round(2)          # join on price, then filter on dates
        news["key"] = news["first_prev"].round(2)
        m = olds.merge(news, on="key")
        m = m[(m["sid"] != m["sid_new"]) & (m["first_date"] > m["last_date"])
              & ((m["first_date"] - m["last_date"]).dt.days <= max_gap_days)
              & (np.abs(m["first_prev"] - m["last_close"]) < 0.001)          # same price to the paisa
              & (m["last_close"] >= 1.0)                                       # ignore near-zero prices
              & (m["first_symbol"] != m["last_symbol"])]
        m = m[~m["sid"].duplicated(keep=False) & ~m["sid_new"].duplicated(keep=False)]
        have = {l["old_sid"] for l in links}
        for row in m.itertuples(index=False):
            if row.sid not in have:
                links.append({"old_sid": row.sid, "new_sid": row.sid_new, "source": "price continuity",
                              "date": row.first_date})
    if isin_changes:
        have = {l["old_sid"] for l in links}
        lo = last.reset_index()
        fi = first.reset_index().rename(columns={"sid": "sid_new"})
        m = lo.merge(fi, left_on="last_symbol", right_on="first_symbol")
        m = m[(m["sid"] != m["sid_new"]) & (m["first_date"] > m["last_date"])
              & ((m["first_date"] - m["last_date"]).dt.days <= max_gap_days)]
        m = m[~m["sid"].duplicated(keep=False) & ~m["sid_new"].duplicated(keep=False)]
        for row in m.itertuples(index=False):
            if row.sid not in have:
                links.append({"old_sid": row.sid, "new_sid": row.sid_new, "source": "ISIN change, same symbol",
                              "date": row.first_date})
    links = pd.DataFrame(links, columns=["old_sid", "new_sid", "source", "date"])
    if links.empty:
        return rets, links
    mapping = dict(zip(links["old_sid"], links["new_sid"]))
    for _ in range(10):                                    # resolve chains A -> B -> C
        changed = {k: mapping.get(v, v) for k, v in mapping.items()}
        if changed == mapping:
            break
        mapping = changed
    out = rets.copy()
    out["sid"] = out["sid"].replace(mapping)
    out = out.sort_values(["sid", "date"]).drop_duplicates(["sid", "date"], keep="last")
    return out.reset_index(drop=True), links


# ----------------------------------------------------------------------------- exits
def classify_exits(rets: pd.DataFrame, listed_symbols: set, listed_isins: set, end_date,
                   events: pd.DataFrame | None = None, overrides: pd.DataFrame | None = None,
                   min_gap_days: int = 30, default_returns: dict | None = None) -> pd.DataFrame:
    """One row per security that stopped trading before end_date and is not currently listed."""
    default_returns = default_returns or DEFAULT_RETURNS
    end_date = pd.Timestamp(end_date)
    r = rets.sort_values("date")
    last = r.groupby("sid").agg(last_date=("date", "max"), symbol=("symbol", "last"),
                                series=("series", "last"), isin=("isin", "last"),
                                last_close=("close", "last"))
    gone = last[(last["last_date"] < end_date - pd.Timedelta(days=min_gap_days))
                & ~last["symbol"].isin(listed_symbols)
                & ~last.index.isin(listed_isins)
                & ~last["isin"].isin(listed_isins)].copy()
    if gone.empty:
        return gone.assign(exit_type=pd.Series(dtype=str), exit_return=pd.Series(dtype=float),
                           source=pd.Series(dtype=str))
    # behaviour over the final three months
    tail = r.merge(gone[["last_date"]], left_on="sid", right_index=True)
    tail = tail[tail["date"] > tail["last_date"] - pd.Timedelta(days=91)]
    days_all = pd.Series(r["date"].unique())
    stats = tail.groupby("sid").agg(n_days=("date", "nunique"),
                                    t4t=("series", lambda s: float((s != "EQ").mean())))
    gone = gone.join(stats)
    gone["window_days"] = [((days_all > d - pd.Timedelta(days=91)) & (days_all <= d)).sum()
                           for d in gone["last_date"]]
    gone["trading_share"] = gone["n_days"] / gone["window_days"].clip(lower=1)
    gone["exit_type"] = np.where((gone["t4t"] > 0.5) | (gone["trading_share"] < 0.5), "compulsory", "other")
    gone["source"] = "rule"
    if events is not None and len(events):
        sch = events[events["type"] == "scheme"].dropna(subset=["sid"])
        if len(sch):
            j = gone.reset_index()[["sid", "last_date"]].merge(sch[["sid", "ex_date"]], on="sid")
            j = j[(j["ex_date"] >= j["last_date"] - pd.Timedelta(days=365))
                  & (j["ex_date"] <= j["last_date"] + pd.Timedelta(days=60))]
            gone.loc[gone.index.isin(j["sid"]), ["exit_type", "source"]] = ["merger", "corporate action"]
    gone["exit_return"] = gone["exit_type"].map(default_returns)
    if overrides is not None and len(overrides):
        ov = overrides.copy()
        key = "sid" if "sid" in ov.columns else "symbol"
        for o in ov.itertuples(index=False):
            k = getattr(o, key)
            hit = gone.index == k if key == "sid" else gone["symbol"] == k
            if not np.any(hit):
                continue
            if hasattr(o, "exit_type") and isinstance(o.exit_type, str) and o.exit_type:
                gone.loc[hit, "exit_type"] = o.exit_type
            if hasattr(o, "exit_price") and pd.notna(getattr(o, "exit_price", np.nan)):
                gone.loc[hit, "exit_return"] = float(o.exit_price) / gone.loc[hit, "last_close"] - 1.0
            elif hasattr(o, "exit_return") and pd.notna(getattr(o, "exit_return", np.nan)):
                gone.loc[hit, "exit_return"] = float(o.exit_return)
            gone.loc[hit, "source"] = "manual override"
    return gone.drop(columns=["n_days", "window_days"])


# ----------------------------------------------------------------------------- monthly panel
def complete_monthly_panel(mp: pd.DataFrame) -> pd.DataFrame:
    """Add months in which a security did not trade, between its first and last month.

    Such months get ret = 0 (price carried at the last close), n_days = 0 and no_trade = True.
    The price change over a non-trading spell is captured when trading resumes, because the
    resumption day's return is measured from the last traded close.
    """
    rng = mp.groupby("sid")["month"].agg(["min", "max"])
    full = pd.concat([pd.DataFrame({"sid": s, "month": pd.period_range(a, b, freq="M")})
                      for s, (a, b) in rng.iterrows()], ignore_index=True)
    out = full.merge(mp, on=["sid", "month"], how="left")
    out["no_trade"] = out["n_days"].isna()
    out["ret"] = out["ret"].fillna(0.0)
    out["n_days"] = out["n_days"].fillna(0).astype(int)
    out["close"] = out.groupby("sid")["close"].ffill()
    out["symbol"] = out.groupby("sid")["symbol"].ffill()
    return out


def apply_exits(mp: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """Add each exit return in the month after the security's last trade."""
    out = mp.copy()
    out["exit_type"] = pd.Series(pd.NA, index=out.index, dtype="string")
    if exits is None or exits.empty:
        return out
    ex = exits.reset_index()[["sid", "last_date", "exit_type", "exit_return", "symbol"]].copy()
    ex["month"] = (ex["last_date"] + pd.offsets.MonthBegin(1)).dt.to_period("M")
    new = pd.DataFrame({"sid": ex["sid"], "month": ex["month"], "ret": ex["exit_return"],
                        "n_days": 0, "symbol": ex["symbol"], "no_trade": True,
                        "exit_type": ex["exit_type"].astype("string")})
    out = pd.concat([out, new], ignore_index=True)
    return out.sort_values(["sid", "month"]).drop_duplicates(["sid", "month"], keep="last").reset_index(drop=True)
