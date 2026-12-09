"""Model inputs by month (methodology Sections 3.4-3.5, 4.1).

Inputs per stock-month: ranked characteristics x_* (main specification: all of Table 1 except
trade size), missing-value indicators m_* and the macro states z_t (main specification: short
rate, market volatility, INR/USD change, Brent change; the term spread is robustness-only because
the 10-year yield is missing in 1997-2004). Macro states are standardised with training-period
means and standard deviations.

Targets: excess return over month t+1. A formation month is used only if its target month lies
inside the period being used (training or validation), so no return after the period's end enters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z_MAIN = ["z_short_rate", "z_log_rv", "z_dlog_inr", "z_dlog_brent"]
EXCLUDE_X = {"x_trade_size"}
EXCLUDE_M = {"m_trade_size"}


def feature_columns(panel: pd.DataFrame, z_cols=Z_MAIN):
    x = [c for c in panel.columns if c.startswith("x_") and c not in EXCLUDE_X]
    m = [c for c in panel.columns if c.startswith("m_") and c not in EXCLUDE_M]
    return x + m, list(z_cols)


def period_months(design: dict, which: str):
    """Formation months whose target month falls inside the period."""
    start = pd.Period(design["panel_start"], "M")
    tr_end = pd.Period(design["train_end"], "M")
    va_end = pd.Period(design["valid_end"], "M")
    if which == "train":
        return pd.period_range(start, tr_end - 1, freq="M")
    if which == "valid":
        return pd.period_range(tr_end, va_end - 1, freq="M")
    raise ValueError(which)


@dataclass
class MonthData:
    sids: list            # training universe U_t
    X: np.ndarray         # inputs, float32 [n_U, p]
    y: np.ndarray         # excess return over t+1 (NaN allowed)
    P_idx: np.ndarray     # positions in U of the investment-universe stocks, in covariance order
    P_sids: list


def build_month_data(panel: pd.DataFrame, sigmas: dict, train_months, x_cols, z_cols) -> tuple[dict, dict]:
    zt = panel[panel["month"].isin(train_months)].drop_duplicates("month")[z_cols]
    z_mu, z_sd = zt.mean(), zt.std().replace(0, 1.0)
    out = {}
    for t, g in panel.groupby("month"):
        g = g.reset_index(drop=True)
        X = np.hstack([g[x_cols].fillna(0.0).values, ((g[z_cols] - z_mu) / z_sd).fillna(0.0).values]).astype(np.float32)
        sids = list(g["sid"])
        pos = {s: i for i, s in enumerate(sids)}
        if t in sigmas:
            P_sids = list(sigmas[t][0])
            P_idx = np.array([pos[s] for s in P_sids])
        else:
            P_sids, P_idx = [], np.array([], int)
        out[t] = MonthData(sids, X, g["exret_next"].values.astype(float), P_idx, P_sids)
    return out, {"z_mean": z_mu.to_dict(), "z_sd": z_sd.to_dict()}
