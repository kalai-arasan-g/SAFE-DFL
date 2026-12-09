"""Loss terms (methodology Section 8)."""
from __future__ import annotations

import math

import numpy as np
import torch

SQRT2 = math.sqrt(2.0)


def rank_gauss(y: torch.Tensor) -> torch.Tensor:
    n = y.numel()
    r = torch.argsort(torch.argsort(y)).to(y.dtype) + 1.0
    p = r / (n + 1.0)
    return SQRT2 * torch.erfinv(2 * p - 1)


def rnc(mu: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of forecasts with rank-Gaussianised realised returns (Section 8.1)."""
    g = rank_gauss(y)
    a, b = mu - mu.mean(), g - g.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-12)


def huber(mu, y, delta):
    e = (mu - y).abs()
    return torch.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta)).mean()


def fit_terms(mu: torch.Tensor, y_np: np.ndarray):
    """(RNC, Huber) for one month; Huber delta = cross-sectional median absolute deviation."""
    ok = np.isfinite(y_np)
    y = torch.as_tensor(y_np[ok], dtype=mu.dtype)
    m = mu[torch.as_tensor(ok)]
    delta = float(np.median(np.abs(y_np[ok] - np.median(y_np[ok])))) or 1e-3
    return rnc(m, y), huber(m, y, delta)


def fit_loss(pairs, alpha: float = 0.1):
    r = torch.stack([p[0] for p in pairs]).mean()
    h = torch.stack([p[1] for p in pairs]).mean()
    return -r + alpha * h, r.detach(), h.detach()


def utility(r: torch.Tensor, gamma_u: float) -> torch.Tensor:
    return r.mean() - 0.5 * gamma_u * r.var(unbiased=False)


def student_t_mean(r: torch.Tensor, nu: float = 3.0) -> torch.Tensor:
    """Fat-tail-robust mean (version 5): one reweighting step of the Student-t location M-estimator.
    Weights w_t = (nu + 1) / (nu + z_t^2), z_t = (r_t - median) / (1.4826 MAD), so months far in
    the tails (crashes, rallies) count less. nu = 3 follows the 'inverse cubic law' of stock-return
    tails (Gopikrishnan et al. 1998). Fully differentiable (median/MAD by subgradient)."""
    m = r.median()
    s = 1.4826 * (r - m).abs().median() + 1e-8
    z = (r - m) / s
    w = (nu + 1.0) / (nu + z ** 2)
    return (w * r).sum() / w.sum()


def robust_utility(r: torch.Tensor, gamma_u: float, nu: float = 3.0) -> torch.Tensor:
    """Student-t robust mean minus the ordinary variance penalty: tails are down-weighted when
    estimating the reward, but tail risk is still fully charged in the risk term."""
    return student_t_mean(r, nu) - 0.5 * gamma_u * r.var(unbiased=False)


def sharpe_cap(r: torch.Tensor, h: float = 1.0) -> torch.Tensor:
    sr = math.sqrt(12) * r.mean().abs() / (r.std(unbiased=False) + 1e-12)
    return torch.clamp(sr - h, min=0.0) ** 2


def nw_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def nw_se_mean(x: np.ndarray, lags: int | None = None) -> np.ndarray:
    """Newey-West (Bartlett) standard error of the column means of x [T, K]."""
    x = np.asarray(x, float)
    T = x.shape[0]
    L = nw_lags(T) if lags is None else lags
    z = x - x.mean(0)
    s = (z ** 2).sum(0) / T
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (z[l:] * z[:-l]).sum(0) / T
    return np.sqrt(np.maximum(s, 1e-20) / T)


PRIOR = (0.005, float("inf"))   # ex-ante expected monthly excess return of the portfolio; weight inf = use it alone


def b_value(mean, second, T, floor: bool = True, prior=PRIOR):
    """b = m / (var + m^2), var = window variance of the portfolio return (Section 8.3, version 3).
    m is the expected monthly excess return: the window mean shrunk toward mu0 with weight T0
    months, m = (T mean + T0 mu0) / (T + T0); with T0 = inf (the default) m = mu0, an ex-ante
    equity premium. In the first training period the portfolio lost 1-2% a month over most
    estimation windows (the 2000-03 bear market), which makes a data-based b negative: M = 1 - b r
    would then be high when the portfolio does well, the opposite of a discount factor. The ex-ante
    premium keeps the SDF economically meaningful; the variance still comes from the data. With
    prior None the plain sample value E[r]/E[r^2] is used. A negative b is set to zero when floor
    is on (M = 1)."""
    var = max(second - mean ** 2, 1e-12)
    if prior is not None:
        mu0, T0 = prior
        mean = mu0 if np.isinf(T0) else (T * mean + T0 * mu0) / (T + T0)
    b = mean / (var + mean ** 2)
    return max(b, 0.0) if floor else b


def sdf_b(r_est: torch.Tensor, floor: bool = True, prior=PRIOR) -> torch.Tensor:
    """b on the estimation window, detached."""
    r = r_est.detach()
    return torch.tensor(b_value(float(r.mean()), float((r ** 2).mean()), r.numel(), floor, prior), dtype=r.dtype)


def euler(r_est: torch.Tensor, r_sc: torch.Tensor, R_sc: np.ndarray, s_frozen: np.ndarray, floor: bool = True,
          prior=PRIOR):
    """Mean squared standardised pricing error of the test portfolios over the scoring window.
    Returns (loss or None if E[M] <= 0, b, mean M, share of months with M < 0, raw errors)."""
    b = sdf_b(r_est, floor, prior)
    M = 1.0 - b * r_sc
    R = torch.as_tensor(R_sc, dtype=r_sc.dtype)
    e = (M[:, None] * R).mean(0)
    mM = float(M.mean())
    if mM <= 0:
        return None, float(b), mM, float((M < 0).float().mean()), e.detach().numpy()
    et = e / torch.as_tensor(s_frozen, dtype=r_sc.dtype)
    return (et ** 2).mean(), float(b), mM, float((M < 0).float().mean()), e.detach().numpy()


def frozen_se(r_est: np.ndarray, r_sc: np.ndarray, R_sc: np.ndarray, floor: bool = True, prior=PRIOR) -> np.ndarray:
    b = b_value(float(r_est.mean()), float((r_est ** 2).mean()), len(r_est), floor, prior)
    M = 1.0 - b * r_sc
    return nw_se_mean(M[:, None] * R_sc)
