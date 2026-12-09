"""Out-of-sample evaluation (methodology Section 11).

Monthly net excess returns of each strategy over the test period. Reported: mean, volatility,
Sharpe ratio, certainty-equivalent utility (with the refit's gamma), maximum drawdown, turnover
and costs. Comparisons between strategies are paired:
  * mean difference: Newey-West t-statistic;
  * certainty-equivalent and Sharpe-ratio differences: stationary bootstrap (Politis-Romano,
    mean block length 6 months) of the paired monthly returns, recentred two-sided p-values;
  * pricing of the 8 test portfolios by each strategy's SDF M = 1 - b r, with b from the
    ex-ante premium used in training: HAC Wald statistic (chi-square, K degrees of freedom) and a
    stationary-bootstrap p-value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .losses import nw_lags


def nw_lrv(x: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Newey-West long-run covariance of the columns of x [T, K]."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    T = x.shape[0]
    L = nw_lags(T) if lags is None else lags
    z = x - x.mean(0)
    S = z.T @ z / T
    for l in range(1, L + 1):
        G = z[l:].T @ z[:-l] / T
        S += (1 - l / (L + 1)) * (G + G.T)
    return S


def perf(r: pd.Series, gamma: pd.Series | float, turnover=None, cost=None) -> dict:
    r = r.dropna()
    g = float(np.mean(gamma.reindex(r.index))) if isinstance(gamma, pd.Series) else float(gamma)
    wealth = (1 + r).cumprod()
    wealth = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)])  # include initial capital
    dd = float((wealth / wealth.cummax() - 1).min())
    out = dict(months=len(r), mean_ann=12 * r.mean(), vol_ann=np.sqrt(12) * r.std(), sharpe=np.sqrt(12) * r.mean() / r.std(),
               ce_utility_m=r.mean() - 0.5 * g * r.var(ddof=0), max_drawdown=dd, hit_rate=float((r > 0).mean()))
    if turnover is not None:
        out["turnover_m"] = float(turnover.reindex(r.index).mean())
    if cost is not None:
        out["cost_bp_m"] = float(1e4 * cost.reindex(r.index).mean())
    return out


def stationary_bootstrap_idx(T: int, mean_block: float, rng) -> np.ndarray:
    idx = np.empty(T, int)
    idx[0] = rng.integers(T)
    p = 1.0 / mean_block
    for t in range(1, T):
        idx[t] = rng.integers(T) if rng.random() < p else (idx[t - 1] + 1) % T
    return idx


def _sharpe(x):
    return np.sqrt(12) * x.mean(0) / x.std(0, ddof=1)


def compare(a: pd.Series, b: pd.Series, gamma: float, draws: int = 5000, mean_block: float = 6, seed: int = 0) -> dict:
    """Paired comparison of strategy a against b."""
    df = pd.concat([a, b], axis=1).dropna()
    x = df.values
    d = x[:, 0] - x[:, 1]
    T = len(d)
    se = np.sqrt(nw_lrv(d)[0, 0] / T)
    t_mean = d.mean() / se
    ce = lambda m: m.mean(0) - 0.5 * gamma * m.var(0)
    obs_ce = float(np.subtract(*ce(x)))
    obs_sr = float(np.subtract(*_sharpe(x)))
    rng = np.random.default_rng(seed)
    bce, bsr = np.empty(draws), np.empty(draws)
    for i in range(draws):
        xb = x[stationary_bootstrap_idx(T, mean_block, rng)]
        bce[i] = np.subtract(*ce(xb))
        bsr[i] = np.subtract(*_sharpe(xb))
    p = lambda bs, obs: float(np.mean(np.abs(bs - bs.mean()) >= abs(obs)))
    return dict(months=T, mean_diff_ann=12 * d.mean(), mean_diff_t_nw=float(t_mean),
                mean_diff_p_nw=float(2 * stats.norm.sf(abs(t_mean))),
                ce_diff_m=obs_ce, ce_diff_p_boot=p(bce, obs_ce), ce_diff_ci95=(float(np.quantile(bce, 0.025)), float(np.quantile(bce, 0.975))),
                sharpe_diff=obs_sr, sharpe_diff_p_boot=p(bsr, obs_sr),
                sharpe_diff_ci95=(float(np.quantile(bsr, 0.025)), float(np.quantile(bsr, 0.975))),
                corr=float(np.corrcoef(x.T)[0, 1]))


def pricing_test(r: pd.Series, R: pd.DataFrame, mu0: float = 0.005, draws: int = 2000, mean_block: float = 6, seed: int = 0) -> dict:
    """Do the strategy's SDF M = 1 - b r price the test portfolios? H0: E[M R_k] = 0 for all k."""
    df = pd.concat([r.rename("_r"), R], axis=1).dropna()
    rr, RR = df["_r"].values, df.drop(columns="_r").values
    T, K = RR.shape

    def wald(rv, Rv, centre=None):
        b = mu0 / (rv.var() + mu0 ** 2)
        g = (1 - b * rv)[:, None] * Rv
        e = g.mean(0) - (0 if centre is None else centre)
        S = nw_lrv(g) / T
        return float(e @ np.linalg.pinv(S) @ e), g.mean(0), b

    W, e, b = wald(rr, RR)
    rng = np.random.default_rng(seed)
    Wb = np.empty(draws)
    for i in range(draws):
        ix = stationary_bootstrap_idx(T, mean_block, rng)
        Wb[i] = wald(rr[ix], RR[ix], centre=e)[0]
    se = np.sqrt(np.diag(nw_lrv((1 - b * rr)[:, None] * RR)) / T)
    return dict(months=T, b=b, wald=W, p_chi2=float(stats.chi2.sf(W, K)), p_boot=float(np.mean(Wb >= W)),
                rms_error_ann=float(12 * np.sqrt(np.mean(e ** 2))), mean_abs_t=float(np.mean(np.abs(e / se))),
                **{f"err_{c}": float(12 * v) for c, v in zip(df.columns[1:], e)})


def subperiods(index: pd.PeriodIndex, extra: dict | None = None) -> dict:
    """Return-month windows (labels refer to the month the return is earned)."""
    out = {"2008-2013": ("2008-01", "2013-12"), "2014-2019": ("2014-01", "2019-12"), "2020-2025": ("2020-01", "2025-12"),
           "GFC 2008-01..2009-03": ("2008-01", "2009-03"), "COVID 2020-02..2020-04": ("2020-02", "2020-04")}
    out.update(extra or {})
    lo, hi = index.min(), index.max()
    return {k: v for k, v in out.items() if pd.Period(v[1], "M") >= lo and pd.Period(v[0], "M") <= hi}
