"""Daily returns along one continuous price path per security.

Why this exists
  A stock can trade in more than one series (EQ, and BE/BZ trade-for-trade), sometimes on the
  same day and sometimes alternating. The exchange's previous close for a row refers to an
  earlier close, normally in the same series. Building returns as close / previous close from
  whichever series row is chosen each day mixes series: moves get counted twice or dropped.
  This showed up from July 2001 (the move to rolling settlement), when many stocks traded in
  both series.

Method
  1. One row per security and day is chosen (EQ, then BE, then BZ): the price path.
  2. The return is measured from the path's previous close:
         ret = close / (path_lag * adj_factor) - 1
  3. adj_factor captures genuine corporate-action adjustments made by the exchange. It is 1 when
     the exchange's previous close matches, to the paisa, either the same-series previous close
     or the path's previous close (no adjustment), or when the series has no earlier close in
     the data. Otherwise it is
         adj_factor = prev_close / same-series previous close
     i.e. the exchange's adjustment measured within the series it refers to.
  The first observation of a security uses close / prev_close - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import SERIES_PRIORITY, security_id


def path_returns(daily: pd.DataFrame, match_tol: float = 0.001) -> pd.DataFrame:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    d["sid"] = security_id(d).astype(str)
    d["prio"] = d["series"].map(SERIES_PRIORITY).fillna(9)
    d = d[(d["close"] > 0)]
    # same-series previous close (over all rows of that series, chosen or not)
    d = d.sort_values(["sid", "series", "date"])
    d["ss_lag"] = d.groupby(["sid", "series"])["close"].shift(1)
    # the path: one row per security and day
    p = d.sort_values(["sid", "date", "prio"]).drop_duplicates(["sid", "date"], keep="first").copy()
    p["path_lag"] = p.groupby("sid")["close"].shift(1)
    prev = p["prev_close"]
    match_ss = (prev - p["ss_lag"]).abs() <= match_tol
    match_path = (prev - p["path_lag"]).abs() <= match_tol
    # the adjustment can only be measured against an earlier close in the same series; when the
    # series appears for the first time, the previous close refers to a close we never saw
    factor = np.where(match_ss | match_path | ~(p["ss_lag"] > 0), 1.0, prev / p["ss_lag"])
    factor = np.where(np.isfinite(factor) & (factor > 0), factor, 1.0)
    p["adj_factor"] = factor
    first = p["path_lag"].isna()
    p["ret"] = np.where(first, np.where(prev > 0, p["close"] / prev - 1.0, np.nan),
                        p["close"] / (p["path_lag"] * p["adj_factor"]) - 1.0)
    p["dividend"] = 0.0
    prev_series = p.groupby("sid")["series"].shift(1)
    p["series_switch"] = (prev_series.notna() & (p["series"].astype(str) != prev_series.astype(str))).astype(bool)
    return p.drop(columns=["prio"]).sort_values(["sid", "date"]).reset_index(drop=True)
