"""Test portfolios for the pricing penalty (methodology Section 8.3).

K = 8 long-only portfolios of the investment universe P_t, formed with information at t and
rebalanced monthly: equal-weighted; traded-value-weighted; and equal-weighted top quintiles on
momentum 12-1, 52-week-high proximity, low total volatility, low beta, short-term reversal
(prior-month losers) and illiquidity (high Amihud). Returns are net of each portfolio's own trading
costs, computed with the cost model of Section 6 at the same AUM as the learned portfolio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import trade_cost

SORTS = {"mom12": ("raw_mom12", False), "hi52": ("raw_hi52", False), "lowvol": ("raw_tvol", True),
         "lowbeta": ("raw_beta", True), "reversal": ("raw_rev", True), "illiq": ("raw_amihud", False)}
NAMES = ["ew", "tvw"] + list(SORTS)


def target_weights(rows: pd.DataFrame) -> dict:
    r = rows.set_index("sid")
    out = {"ew": pd.Series(1.0 / len(r), index=r.index),
           "tvw": r["tv_3m"] / r["tv_3m"].sum()}
    for name, (col, asc) in SORTS.items():
        x = r[col].dropna()
        k = max(1, int(round(0.2 * len(x))))
        sel = x.sort_values(ascending=asc).index[:k]
        out[name] = pd.Series(1.0 / k, index=sel)
    return out


def build(panel_P: pd.DataFrame, bt, months) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Net and gross excess returns (index: formation month t, return over t+1) and turnover."""
    P = {t: g for t, g in panel_P.groupby("month")}
    prev = {k: (pd.Series(dtype=float), None) for k in NAMES}
    net, gross, turn = [], [], []
    for t in months:
        rows = P[t].set_index("sid")
        tw = target_weights(P[t])
        rn, rg, to = {}, {}, {}
        for k in NAMES:
            w_prev, pt = prev[k]
            if pt is not None and len(w_prev):
                R = P[pt].set_index("sid").loc[w_prev.index, "ret_next"].fillna(0.0)
                wp = w_prev * (1 + R) / (1 + float((w_prev * R).sum()))
            else:
                wp = pd.Series(dtype=float)
            w = tw[k]
            allsids = w.index.union(wp.index)
            d = w.reindex(allsids, fill_value=0.0) - wp.reindex(allsids, fill_value=0.0)
            c, kk = bt.coefficients(list(allsids), t)
            cost = trade_cost(d.values, c, kk)
            ex = rows.loc[w.index, "exret_next"]
            ex = ex.fillna(-rows.loc[w.index, "rf_next"])
            rg[k] = float((w * ex).sum())
            rn[k] = rg[k] - cost
            to[k] = float(d.abs().sum())
            prev[k] = (w, t)
        net.append(pd.Series(rn, name=t)); gross.append(pd.Series(rg, name=t)); turn.append(pd.Series(to, name=t))
    return pd.DataFrame(net), pd.DataFrame(gross), pd.DataFrame(turn)
