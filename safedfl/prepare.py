"""Risk-model and cost inputs for any period (the same steps as the Phase 2 notebook, Sections 4-5).
Every input for formation month t uses data up to the end of month t only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .costs import c_stat, corwin_schultz, fill_spreads, liquidity_inputs, load_schedule
from .risk import daily_regressions, month_covariance

DAILY_COLS = ["sid", "date", "ret", "close", "high", "low", "adj_factor", "traded_value"]


def load_daily(path, end_ts) -> pd.DataFrame:
    avail = pq.ParquetFile(path).schema.names
    cols = [c for c in DAILY_COLS if c in avail]
    d = pd.read_parquet(path, columns=cols, filters=[("date", "<=", pd.Timestamp(end_ts))])
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    return d[d["date"] <= pd.Timestamp(end_ts)].reset_index(drop=True)


def trading_days(daily: pd.DataFrame) -> pd.Series:
    return daily.drop_duplicates("date")["date"].dt.to_period("M").value_counts().sort_index()


def build_costs(daily: pd.DataFrame, td: pd.Series) -> pd.DataFrame:
    has_hl = {"high", "low"} <= set(daily.columns)
    spreads = corwin_schultz(daily) if has_hl else pd.DataFrame(columns=["sid", "month", "spread"])
    costs = liquidity_inputs(daily, td).merge(spreads, on=["sid", "month"], how="left").rename(columns={"spread": "spread_raw"})
    return fill_spreads(costs.assign(spread=costs["spread_raw"]))


def build_risk(daily: pd.DataFrame, panel: pd.DataFrame, macro: pd.DataFrame, td: pd.Series, log=print):
    rf_d = (macro["rf"] / td.reindex(macro.index)).rename("rf_d")
    dex = daily[["sid", "date", "ret"]].dropna().copy()
    dex["exret"] = dex["ret"] - dex["date"].dt.to_period("M").map(rf_d).fillna(0.0).values
    F, E = daily_regressions(dex, panel)
    log(f"daily regressions: {len(F):,} days, {F.shape[1]} factors")
    sigmas, info = {}, []
    for t, rows in panel[panel["in_P"]].groupby("month"):
        if (F.index <= t.to_timestamp(how="end")).sum() < 120:
            continue
        sids, Sig, inf = month_covariance(t, rows, F, E)
        sigmas[t] = (sids, Sig)
        info.append(dict(month=t, **inf))
    return sigmas, pd.DataFrame(info).set_index("month")


def cstat_series(months, schedule_path=None) -> pd.Series:
    sched = load_schedule(schedule_path)
    return pd.Series({m: c_stat(sched, m.to_timestamp(how="end")) for m in months})


def bias_statistic(panel_P: pd.DataFrame, sigmas: dict, n_random: int = 20, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    P = {t: g.set_index("sid") for t, g in panel_P.groupby("month")}
    z = {"equal-weighted": []} | {f"random {k}": [] for k in range(n_random)}
    for t, (sids, Sig) in sigmas.items():
        ex = P[t].loc[sids, "exret_next"].values
        ok = np.isfinite(ex)
        for name in z:
            w = np.ones(len(sids)) if name == "equal-weighted" else rng.dirichlet(np.ones(len(sids)) * 0.3)
            w = np.where(ok, w, 0); w = w / w.sum()
            z[name].append(float(w @ np.nan_to_num(ex)) / np.sqrt(w @ Sig @ w))
    return pd.Series({k: np.std(v) for k, v in z.items()})
