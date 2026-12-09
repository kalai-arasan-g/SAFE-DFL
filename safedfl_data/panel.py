"""Daily returns, monthly returns and the point-in-time universe (methodology Sections 3.2-3.3).

Daily return = (close + dividend) / prev_close - 1, using the exchange's previous close,
which is adjusted for splits and bonuses on the ex-date. Adjustments are verified separately
against corporate-action records (verify_adjustments).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SERIES_PRIORITY = {"EQ": 0, "BE": 1, "BZ": 2}   # trade-for-trade segments continue the same stock


def security_id(daily: pd.DataFrame) -> pd.Series:
    """Identify securities by ISIN, carrying ISINs back to the years before they were in the files.

    Early bhavcopy files have no ISIN column. Without a back-fill, every stock would look like a
    new security on the day ISINs first appear, resetting its history. Each symbol is therefore
    given the ISIN it carries the first time an ISIN is observed for it, and that ISIN is used for
    the same symbol's earlier rows. Symbols that never appear with an ISIN (e.g. delisted before
    ISINs were added) keep a symbol-based id. Symbol changes before the ISIN era are not linked
    here; that needs a symbol-change table (Step 2).
    """
    isin = daily["isin"].astype("string").str.strip()
    has = isin.notna() & (isin.str.len() > 0)
    first = (daily.loc[has, ["date", "symbol"]].assign(isin=isin[has])
             .sort_values("date").drop_duplicates("symbol")[["symbol", "isin"]])
    sym_to_isin = dict(zip(first["symbol"], first["isin"]))
    backfill = daily["symbol"].map(sym_to_isin).astype("string")
    sid = isin.where(has, backfill)
    return sid.where(sid.notna(), "SYM:" + daily["symbol"].astype(str))


def daily_returns(daily: pd.DataFrame, dividends: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per security and trading day, with a corporate-action-adjusted total return.

    dividends: optional frame with columns [sid, date, dividend] (cash per share, ex-date).
    """
    d = daily.copy()
    d["sid"] = security_id(d).astype(str)
    d["prio"] = d["series"].map(SERIES_PRIORITY).fillna(9)
    d["_code"] = pd.factorize(d["sid"])[0]            # integer key: much faster to sort
    d = (d.sort_values(["_code", "date", "prio"]).drop_duplicates(["_code", "date"], keep="first")
           .drop(columns="_code"))
    d["dividend"] = 0.0
    if dividends is not None and len(dividends):
        d = d.drop(columns="dividend").merge(dividends[["sid", "date", "dividend"]],
                                             on=["sid", "date"], how="left")
        d["dividend"] = d["dividend"].fillna(0.0)
    valid = (d["prev_close"] > 0) & (d["close"] > 0)
    d["ret"] = np.where(valid, (d["close"] + d["dividend"]) / d["prev_close"] - 1.0, np.nan)
    return d.drop(columns="prio").reset_index(drop=True)


def verify_adjustments(rets: pd.DataFrame, actions: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Compare the exchange's implied adjustment with the corporate action's terms.

    actions: columns [sid, ex_date, ratio], where ratio is the expected price factor
             (e.g. 0.5 for a 1:1 bonus or a 2-for-1 split).
    Returns one row per action with the implied ratio close_{d-1}/prev_close_d and a flag.
    """
    r = rets.sort_values(["sid", "date"]).copy()
    r["close_lag"] = r.groupby("sid")["close"].shift(1)
    r["implied_ratio"] = r["prev_close"] / r["close_lag"]
    m = actions.merge(r[["sid", "date", "implied_ratio"]], left_on=["sid", "ex_date"],
                      right_on=["sid", "date"], how="left")
    m["abs_error"] = (m["implied_ratio"] - m["ratio"]).abs() / m["ratio"]
    m["ok"] = m["abs_error"] <= tol
    return m.drop(columns="date")


def monthly_panel(rets: pd.DataFrame) -> pd.DataFrame:
    """Monthly total returns and liquidity statistics per security (vectorised)."""
    r = rets[["sid", "date", "ret", "traded_value", "close", "symbol"]].copy()
    r["month"] = r["date"].dt.to_period("M")
    r["lr"] = np.log1p(r["ret"])                     # sum of log returns = compounded return
    r = r.sort_values(["sid", "date"])
    out = (r.groupby(["sid", "month"], sort=True)
             .agg(lr=("lr", "sum"), n_days=("ret", "count"),
                  med_traded_value=("traded_value", "median"),
                  close=("close", "last"), symbol=("symbol", "last"))
             .reset_index())
    out["ret"] = np.expm1(out.pop("lr"))
    return out[["sid", "month", "ret", "n_days", "med_traded_value", "close", "symbol"]]


def universe(panel: pd.DataFrame, trading_days: pd.Series, n_train: int = 500, n_invest: int = 200,
             min_history: int = 12, min_trading_share: float = 0.8) -> pd.DataFrame:
    """Point-in-time universe at each month-end (methodology Section 3.2).

    trading_days: exchange trading days per month (index: Period[M]).
    Ranking uses the median daily traded value over the previous three months, information
    available at the end of month t only.
    """
    p = panel.sort_values(["sid", "month"]).copy()
    p["td"] = p["month"].map(trading_days)
    g = p.groupby("sid")
    p["tv_3m"] = g["med_traded_value"].transform(lambda x: x.rolling(3, min_periods=3).median())
    p["share_3m"] = (g["n_days"].transform(lambda x: x.rolling(3, min_periods=3).sum())
                     / g["td"].transform(lambda x: x.rolling(3, min_periods=3).sum()))
    p["history"] = g.cumcount() + 1
    elig = p[(p["history"] >= min_history) & (p["share_3m"] >= min_trading_share)
             & p["tv_3m"].notna()].copy()
    elig["rank"] = elig.groupby("month")["tv_3m"].rank(ascending=False, method="first")
    elig["in_U"] = elig["rank"] <= n_train
    elig["in_P"] = elig["rank"] <= n_invest
    return elig.loc[elig["in_U"], ["sid", "month", "symbol", "tv_3m", "rank", "in_P"]]
