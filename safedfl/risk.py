"""Factor risk model (methodology Section 5).

Daily cross-sectional regressions on the training universe of the previous month-end:
    R^e_{i,d} = beta_i f^mkt_d + sum_s 1{i in s} f^s_d + sum_j chi_ij f^j_d + e_{i,d}
weighted by sqrt(traded value). Styles: momentum 12-1, reversal, total volatility, traded value,
Amihud illiquidity (ranked characteristics, standardised). At each month-end t, for the
investment universe P_t:
  * three statistical factors: principal components of the trailing 252-day residuals;
  * factor covariance F_t: exponentially weighted (half-life 90 days), Newey-West with 2 lags;
  * specific variances D_t: exponentially weighted residual variances after the statistical
    factors (half-life 60 days), shrunk toward the sector-and-size-group mean (weight 0.3);
  * Sigma_t = 21 (B F B' + D) + 1e-6 I.
Only data up to month-end t enter Sigma_t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STYLES = ["mom12", "rev", "tvol", "tv", "amihud"]
NO_SECTOR = "Unclassified"


def exposures(rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Exposure matrix (index sid) and regression weights for one month of the panel."""
    r = rows.set_index("sid")
    w = np.sqrt(r["tv_3m"].clip(lower=1.0).values)
    beta = r["raw_beta"].clip(-1.0, 3.0).fillna(1.0)
    X = pd.DataFrame({"mkt": beta}, index=r.index)
    sec = pd.get_dummies(r["sector"].fillna(NO_SECTOR)).astype(float)
    sec.columns = ["sec:" + c for c in sec.columns]
    X = pd.concat([X, sec], axis=1)
    for s in STYLES:
        x = r[f"x_{s}"].astype(float).fillna(0.0)
        mu = np.average(x, weights=w)
        sd = np.sqrt(np.average((x - mu) ** 2, weights=w))
        X["sty:" + s] = (x - mu) / sd if sd > 0 else 0.0
    return X, w


def daily_regressions(daily_ex: pd.DataFrame, panel: pd.DataFrame, ridge: float = 1e-8):
    """Factor returns (date x factor) and residuals (date x sid).
    Days of month t+1 use the exposures and universe of month t."""
    R = daily_ex.pivot_table(index="date", columns="sid", values="exret", aggfunc="first").sort_index()
    months = R.index.to_period("M")
    fr, res = {}, {}
    for t, rows in panel.groupby("month"):
        days = R.index[months == t + 1]
        if len(days) == 0:
            continue
        X, w = exposures(rows)
        w = pd.Series(w, index=X.index)
        cols = [c for c in X.index if c in R.columns]
        X, w = X.loc[cols], w.loc[cols].values
        X = X.loc[:, (X != 0).any()]
        Xv = X.values
        for d in days:
            y = R.loc[d, cols].values
            ok = np.isfinite(y)
            if ok.sum() <= Xv.shape[1] + 5:
                continue
            Xo, yo, wo = Xv[ok], y[ok], w[ok]
            keep = (Xo != 0).any(axis=0)
            Xk = Xo[:, keep]
            A = Xk * wo[:, None]
            G = A.T @ Xk
            G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
            f = np.linalg.solve(G, A.T @ yo)
            fr[d] = pd.Series(f, index=X.columns[keep])
            e = np.full(len(cols), np.nan)
            e[ok] = yo - Xk @ f
            res[d] = pd.Series(e, index=cols)
    F = pd.DataFrame(fr).T.sort_index()
    E = pd.DataFrame(res).T.sort_index()
    return F, E


def _ew_weights(n: int, half_life: float) -> np.ndarray:
    w = 0.5 ** (np.arange(n)[::-1] / half_life)
    return w / w.sum()


def ew_cov_nw(X: np.ndarray, half_life: float = 90, lags: int = 2) -> np.ndarray:
    """Exponentially weighted covariance with a Newey-West (Bartlett) adjustment; PSD-clipped."""
    n = X.shape[0]
    w = _ew_weights(n, half_life)
    mu = w @ X
    Z = X - mu
    S = (Z * w[:, None]).T @ Z
    for l in range(1, lags + 1):
        wl = w[l:] / w[l:].sum()
        G = (Z[l:] * wl[:, None]).T @ Z[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    S = (S + S.T) / 2
    ev, V = np.linalg.eigh(S)
    return (V * np.clip(ev, 0, None)) @ V.T


def ew_var(E: np.ndarray, half_life: float = 60, min_obs: int = 60) -> np.ndarray:
    """Exponentially weighted variance per column, skipping missing values."""
    n = E.shape[0]
    w = 0.5 ** (np.arange(n)[::-1] / half_life)
    M = np.isfinite(E)
    W = M * w[:, None]
    Ez = np.where(M, E, 0.0)
    sw = W.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (W * Ez).sum(0) / sw
        v = (W * (Ez - mu) ** 2).sum(0) / sw
    v[M.sum(0) < min_obs] = np.nan
    return v


def month_covariance(t, rows_P: pd.DataFrame, F: pd.DataFrame, E: pd.DataFrame, window: int = 252,
                     n_stat: int = 3, hl_f: float = 90, hl_d: float = 60, shrink: float = 0.3,
                     min_obs_pca: int = 120, ridge: float = 1e-6):
    """Sigma_t for the investment universe of month t (rows_P: panel rows of P_t).
    Returns (sids, Sigma, info)."""
    end = t.to_timestamp(how="end")
    Fw = F[F.index <= end].iloc[-window:]
    Ew = E[E.index <= end].iloc[-window:]
    X, _ = exposures(rows_P)
    sids = list(X.index)
    fac = [c for c in X.columns if c in Fw.columns]
    Xb = X[fac]
    Fr = Fw[fac].fillna(0.0).values
    Er = Ew.reindex(columns=sids).values
    # statistical factors from residuals
    obs = np.isfinite(Er).sum(0)
    with np.errstate(invalid="ignore"):
        cm = np.nanmean(np.where(np.isfinite(Er), Er, 0.0), axis=0) * Er.shape[0] / np.maximum(obs, 1)
    Ec = np.where(np.isfinite(Er), Er - cm, 0.0)
    Ec[:, obs < min_obs_pca] = 0.0
    U, s, Vt = np.linalg.svd(Ec, full_matrices=False)
    k = min(n_stat, len(s))
    g = U[:, :k] * s[:k]
    L = Vt[:k].T
    E2 = np.where(np.isfinite(Er), Er - g @ L.T, np.nan)
    G = np.hstack([Fr, g])
    Fcov = ew_cov_nw(G, hl_f, 2)
    d = ew_var(E2, hl_d)
    # shrink toward sector x size-tercile group mean
    size = pd.qcut(rows_P.set_index("sid").loc[sids, "tv_3m"].rank(method="first"), 3, labels=False)
    grp = rows_P.set_index("sid").loc[sids, "sector"].fillna(NO_SECTOR).astype(str) + "|" + size.astype(str)
    dd = pd.Series(d, index=sids)
    gm = dd.groupby(grp.values).transform("mean")
    allm = np.nanmean(d) if np.isfinite(d).any() else 1e-4
    gm = gm.fillna(allm)
    D = np.where(np.isfinite(dd), (1 - shrink) * dd + shrink * gm, gm)
    B = np.hstack([Xb.values, L])
    Sig = 21.0 * (B @ Fcov @ B.T + np.diag(D)) + ridge * np.eye(len(sids))
    info = {"n_days": len(Fw), "n_factors": B.shape[1], "stat_share": float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-30)),
            "spec_share": float(np.mean(21 * D / np.diag(Sig)))}
    return sids, Sig, info
