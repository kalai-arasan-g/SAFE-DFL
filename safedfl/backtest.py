"""Monthly portfolio path, gamma calibration and gradient checks (methodology 7.1-7.5, 10.2, 11.7).

Path, month t (end of month):
  w+_i = w_{i,t-1} (1 + R_{i,t}) / (1 + R^gross_{p,t}),  R^gross = w0 rf + sum w_{i,t-1} R_{i,t}
  stocks held but no longer in P_t are sold in full; their cost C_i(w+_i) is charged to month t+1;
  w_t = layer(mu_t; w+_t);  realised net excess return
  r_{p,t+1} = w_t' R^e_{t+1} - C_t(w_t - w+_t) - sum_{exits} C_i(w+_i).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .costs import cost_coefficients, trade_cost
from .layer import MonthInputs, PortfolioLayer

DUST = 1e-7


class Backtest:
    def __init__(self, panel_P: pd.DataFrame, sigmas: dict, costs: pd.DataFrame, cstat: pd.Series,
                 aum: pd.Series, ubar: float = 0.05, rho: float = 0.10, sbar: float = 0.30, wbar0: float = 0.10,
                 kappa: float = 1.0, Y: float = 0.5, cap_col: str = "cap_group"):
        self.P = {t: g.set_index("sid") for t, g in panel_P.groupby("month")}
        self.months = sorted(m for m in self.P if m in sigmas)
        self.sigmas, self.cstat, self.aum = sigmas, cstat, aum
        self.costs = costs.set_index(["sid", "month"]).sort_index()
        self.par = dict(ubar=ubar, rho=rho, sbar=sbar, wbar0=wbar0, kappa=kappa, Y=Y)
        self.cap_col = cap_col
        self._layers = {}

    # ------------------------------------------------------------------ inputs
    def coefficients(self, sids, t):
        idx = pd.MultiIndex.from_arrays([list(sids), [t] * len(sids)])
        c = self.costs.reindex(idx)
        c_lin, k = cost_coefficients(c["spread"].values, c["sigma"].values, c["adv"].values,
                                     float(self.cstat.loc[t]), float(self.aum.loc[t]), self.par["Y"])
        m = self.par.get("cost_mult", 1.0)          # robustness: all trading costs scaled (default 1)
        return (c_lin * m, k * m) if m != 1.0 else (c_lin, k)

    def month_inputs(self, t) -> MonthInputs:
        sids, Sig = self.sigmas[t]
        rows = self.P[t].loc[sids]
        c_lin, k = self.coefficients(sids, t)
        adv = self.costs.reindex(pd.MultiIndex.from_arrays([sids, [t] * len(sids)]))["adv"].values
        u = np.minimum(self.par["ubar"], self.par["rho"] * np.nan_to_num(adv, nan=0.0) / float(self.aum.loc[t]))
        groups = rows[self.cap_col].astype(str).values if self.cap_col in rows else np.array(["U:" + s for s in sids])
        return MonthInputs(Sigma=Sig, c_lin=c_lin, k_imp=k, u=u, groups=groups, sbar=self.par["sbar"],
                           wbar0=self.par["wbar0"], kappa=self.par["kappa"], meta={"sids": sids})

    def layer(self, t) -> PortfolioLayer:
        if t not in self._layers:
            inp = self.month_inputs(t)
            for name in ("Sigma", "c_lin", "k_imp", "u"):
                if not np.all(np.isfinite(getattr(inp, name))):
                    raise ValueError(f"{t}: non-finite values in {name}")
            self._layers[t] = PortfolioLayer(inp)
        return self._layers[t]

    # ------------------------------------------------------------------ path
    def run(self, mu: dict, gamma, months=None, keep_weights: bool = False, log_every: int = 0,
            start: dict | None = None):
        """start: dict(w=Series, w0=float, prev_t=Period or None). With prev_t None the given weights
        are the starting portfolio itself (no drift), e.g. an equal-weighted start."""
        months = self.months if months is None else [m for m in self.months if m in set(months)]
        w_prev, w0_prev, prev_t = pd.Series(dtype=float), 1.0, None
        first_plus = None
        if start is not None:
            if start.get("prev_t") is None:
                first_plus = start["w"]
            else:
                w_prev, w0_prev, prev_t = start["w"], start["w0"], start["prev_t"]
        rows, weights = [], {}
        for j, t in enumerate(months):
            t0 = time.time()
            sids = self.sigmas[t][0]
            # drift the previous portfolio with month-t returns
            if prev_t is not None and len(w_prev):
                Rprev = self.P[prev_t].loc[w_prev.index, "ret_next"].fillna(0.0)
                rf = float(self.P[prev_t]["rf_next"].iloc[0])
                gross = w0_prev * rf + float((w_prev * Rprev).sum())
                wplus_all = w_prev * (1 + Rprev) / (1 + gross)
            elif first_plus is not None and j == 0:
                wplus_all = first_plus
            else:
                wplus_all = pd.Series(dtype=float)
            wplus = wplus_all.reindex(sids).fillna(0.0).values
            exits = wplus_all[~wplus_all.index.isin(sids)]
            exit_cost = 0.0
            if len(exits):
                ce, ke = self.coefficients(list(exits.index), t)
                exit_cost = trade_cost(exits.values, ce, ke)
            L = self.layer(t)
            if not np.all(np.isfinite(mu[t])):
                raise ValueError(f"{t}: non-finite forecasts")
            g_t = gamma[t] if isinstance(gamma, dict) else gamma       # risk aversion may change at refits
            w, w0 = L.solve(mu[t], wplus, g_t)
            diag = L.diagnostics()
            rowsP = self.P[t].loc[sids]
            ex = rowsP["exret_next"].values
            ex = np.where(np.isfinite(ex), ex, -rowsP["rf_next"].values)
            tc = trade_cost(w - wplus, L.inp.c_lin, L.inp.k_imp)
            gross_ex = float(w @ ex)
            unc = np.array([str(g).startswith("U:") for g in L.inp.groups])
            sec_w = pd.Series(w, index=L.inp.groups)[~unc].groupby(level=0).sum()
            rows.append(dict(month=t, r_net=gross_ex - tc - exit_cost, r_gross=gross_ex, cost=tc + exit_cost,
                             turnover=float(np.abs(w - wplus).sum() + exits.abs().sum()),
                             exante_vol=float(np.sqrt(12 * w @ L.inp.Sigma @ w)), n_hold=int((w > 1e-6).sum()), gamma=g_t,
                             w_unclassified=float(w[unc].sum()), max_w_unclassified=float(w[unc].max()) if unc.any() else 0.0,
                             max_sector=float(sec_w.max()) if len(sec_w) else 0.0, max_w=float(w.max()),
                             polish_fail=L.last.get("polish_fail", ""), solve_s=time.time() - t0, **diag))
            if keep_weights:
                weights[t] = dict(w=pd.Series(w, index=sids), wplus=wplus.copy(), w0=w0)
            w_prev = pd.Series(w, index=sids)[w > DUST]       # positions below 1e-7 of AUM are dropped
            w0_prev, prev_t = w0, t
            if log_every and (j + 1) % log_every == 0:
                print(f"  {t}: {j + 1}/{len(months)} months")
        return pd.DataFrame(rows).set_index("month"), weights


def calibrate_gamma(bt: Backtest, mu: dict, target_vol: float, months, lo: float = 0.05, hi: float = 500.0,
                    iters: int = 12, log=print):
    """Bisection on log(gamma) so that the median ex-ante annualised volatility over `months`
    equals target_vol (methodology 7.1)."""
    def med(g):
        return float(bt.run(mu, g, months)[0]["exante_vol"].median())
    vlo, vhi = med(lo), med(hi)
    log(f"gamma {lo}: median ex-ante vol {vlo:.3f}; gamma {hi}: {vhi:.3f}; target {target_vol:.3f}")
    if not (vhi <= target_vol <= vlo):
        g = lo if target_vol > vlo else hi
        why = "even near risk neutrality the caps keep volatility below it" if g == lo else "even at very high risk aversion volatility stays above it"
        log(f"target outside the attainable range: gamma set to the bound {g} ({why})")
        return g, (vlo if g == lo else vhi)
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        v = med(np.exp(m))
        if v > target_vol:
            a = m
        else:
            b = m
    g = float(np.exp(0.5 * (a + b)))
    return g, med(g)


def gradient_check(layer: PortfolioLayer, mu, wplus, gamma, n_dir: int = 3, h: float = 1e-5, seed: int = 0):
    """Active-set Jacobian-vector products against central finite differences (tight solves),
    and the PyTorch backward pass against the JVP (adjoint identity)."""
    import torch
    from .layer import torch_layer
    rng = np.random.default_rng(seed)
    layer.solve(mu, wplus, gamma)
    base = dict(layer.last)
    errs = []
    for _ in range(n_dir):
        v = rng.normal(size=len(mu))
        v /= np.linalg.norm(v)
        layer.last = base
        j = layer.jvp(v)
        wp = layer.solve(mu + h * v, wplus, gamma)[0]
        wm = layer.solve(mu - h * v, wplus, gamma)[0]
        fd = (wp - wm) / (2 * h)
        nf = np.linalg.norm(fd)
        errs.append(np.linalg.norm(j - fd) / nf if nf > 1e-10 else np.linalg.norm(j))
    # adjoint: <g, J v> == <J' g, v> through torch autograd
    f = torch_layer()
    m = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
    g = rng.normal(size=len(mu))
    out = f(m, layer, wplus, gamma)
    (out * torch.tensor(g)).sum().backward()
    v = rng.normal(size=len(mu))
    lhs, rhs = float(g @ layer.jvp(v)), float(m.grad.numpy() @ v)      # same solution state as the torch pass
    adj = abs(lhs - rhs) / max(abs(lhs), 1e-12)
    layer.solve(mu, wplus, gamma)
    # robustness of the active set: membership tolerance 1e-7 versus 1e-6
    layer.last = base
    j7 = layer.jvp(v)
    j8 = layer.jvp(v, tol=1e-6)
    tol_sens = float(np.linalg.norm(j7 - j8) / max(np.linalg.norm(j7), 1e-12))
    return dict(rel_err_median=float(np.median(errs)), rel_err_max=float(np.max(errs)), adjoint_err=adj,
                tol_sensitivity=tol_sens, n_free=int(layer.active_set()[0].sum()))
