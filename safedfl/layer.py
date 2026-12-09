"""Differentiable portfolio layer (methodology Section 7).

    max_{w, w0}  mu'w - (gamma/2) w' Sigma w - kappa C(w - w+)
    s.t.         1'w + w0 = 1,  0 <= w0 <= wbar0,  0 <= w_i <= u_i,  S w <= sbar,  w_i = w+_i (fixed)
    C(d) = sum_i c_i |d_i| + k_i |d_i|^{3/2}

Forward: CVXPY with Clarabel (power cones). The problem is compiled once per month with mu, w+
and gamma as parameters, so it can be re-solved quickly during training.
Backward: active-set implicit differentiation of the KKT conditions (Section 7.4). On the set F
of free stocks (strictly inside their bounds, trading, not fixed),
    [gamma Sigma_FF + H_FF   E'] [dw_F]   [dmu_F]
    [E                       0 ] [dlam] = [0    ],   H_ii = 0.75 kappa k_i |d_i|^{-1/2},
with E the budget row (if cash is at a bound) and binding sector rows. The matrix is symmetric,
so the vector-Jacobian product solves the same system.

Feasibility (Section 7.5): if the caps cannot hold the whole budget, slack variables with a
penalty of 100 per unit are added to the position and sector caps, and the month is flagged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

TOL = 1e-7        # active-set membership tolerance: above the solver's accuracy (solves at 1e-10)
SOLVE_TOL = 1e-10


@dataclass
class MonthInputs:
    Sigma: np.ndarray
    c_lin: np.ndarray
    k_imp: np.ndarray
    u: np.ndarray
    groups: np.ndarray                 # cap-group label per stock; groups with one member need no row
    sbar: float = 0.30
    wbar0: float = 0.10
    kappa: float = 1.0
    fixed: np.ndarray | None = None    # suspended stocks: weight held at w+
    meta: dict = field(default_factory=dict)


def feasibility(inp: MonthInputs) -> bool:
    """Can the caps hold 1 - wbar0 of capital?"""
    cap = 0.0
    labels = np.asarray(inp.groups)
    for gname in np.unique(labels):
        m = labels == gname
        cap += min(inp.sbar, inp.u[m].sum()) if m.sum() > 1 else inp.u[m].sum()
    return cap + inp.wbar0 >= 1.0 - 1e-9


class PortfolioLayer:
    def __init__(self, inp: MonthInputs, slack: bool | None = None, polish: bool = True):
        self.inp = inp
        self.polish_on = polish
        N = len(inp.c_lin)
        self.N = N
        labels = np.asarray(inp.groups)
        names = [g for g in np.unique(labels) if (labels == g).sum() > 1]
        self.S = np.array([(labels == g).astype(float) for g in names]).reshape(len(names), N)
        self.group_names = names
        self.slack = (not feasibility(inp)) if slack is None else slack
        self.fixed = np.zeros(N, bool) if inp.fixed is None else np.asarray(inp.fixed, bool)
        self.mu = cp.Parameter(N)
        self.wplus = cp.Parameter(N)
        self.gamma = cp.Parameter(nonneg=True)
        w, w0, v = cp.Variable(N), cp.Variable(), cp.Variable(N)
        Lc = np.linalg.cholesky(inp.Sigma)
        d = w - self.wplus
        u = inp.u.copy()
        cons = [cp.sum(w) + w0 == 1, w0 >= 0, w0 <= inp.wbar0, w >= 0, v >= d, v >= -d]
        pen = 0
        if self.slack:
            su = cp.Variable(N, nonneg=True)
            cons.append(w <= u + su)
            pen = 100 * cp.sum(su)
            self._su = su
        else:
            cons.append(w <= u)
        if len(names):
            if self.slack:
                ss = cp.Variable(len(names), nonneg=True)
                cons.append(self.S @ w <= inp.sbar + ss)
                pen = pen + 100 * cp.sum(ss)
                self._ss = ss
            else:
                cons.append(self.S @ w <= inp.sbar)
        if self.fixed.any():
            cons.append(w[self.fixed] == self.wplus[self.fixed])
        cost = inp.c_lin @ v + inp.k_imp @ cp.power(v, 1.5)
        obj = self.mu @ w - self.gamma / 2 * cp.sum_squares(Lc.T @ w) - inp.kappa * cost - pen
        self.prob = cp.Problem(cp.Maximize(obj), cons)
        self.w, self.w0, self.v, self.cons = w, w0, v, cons

    def solve(self, mu, wplus, gamma, tol: float = SOLVE_TOL):
        self.mu.value = np.asarray(mu, float)
        self.wplus.value = np.asarray(wplus, float)
        self.gamma.value = float(gamma)
        try:
            self.prob.solve(solver=cp.CLARABEL, warm_start=False, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
        except cp.error.SolverError:
            self.prob.solve(solver=cp.CLARABEL, warm_start=False, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7,
                            max_iter=500)
        if self.w.value is None:
            raise RuntimeError(f"portfolio layer failed: {self.prob.status}")
        w = np.clip(self.w.value, 0.0, None)
        self.last = dict(mu=np.asarray(mu, float), wplus=np.asarray(wplus, float), gamma=float(gamma), w=w,
                         w0=float(self.w0.value), status=self.prob.status, polished=False)
        if self.polish_on and not self.slack:
            try:
                with np.errstate(all="raise"):
                    self._polish()
            except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
                self.last.update(w=w, w0=float(self.w0.value), polished=False)
                self.last["polish_fail"] = f"numerical: {type(exc).__name__}"
        return self.last["w"], self.last["w0"]

    # ------------------------------------------------------------------ polishing
    def _polish(self, tol_c: float = 1e-6, rounds: int = 25, iters: int = 50):
        """Exact KKT solution by a primal-dual active-set iteration started from the interior-point
        solution. Each round: fixed stocks are put exactly at their bound (0, u) or at w+ (no trade);
        the stationarity equations of the free stocks, the budget (if cash is at a bound) and the
        binding sector caps are solved by damped Newton steps; then stocks or constraints whose
        multipliers have the wrong sign are released, and free stocks that reach a bound or stop
        trading are fixed. The result is accepted only when the classification is consistent: it is
        then the exact optimum, because the problem is strictly convex."""
        L, inp = self.last, self.inp
        mu, g = L["mu"], L["gamma"]
        u, c, k, kap, Sig = inp.u, inp.c_lin, inp.k_imp, inp.kappa, inp.Sigma
        w = L["w"].copy()
        wp = np.where((L["wplus"] <= tol_c) & (w <= tol_c), 0.0, L["wplus"])
        hard = self.fixed.copy()
        d = w - wp
        lo = (w <= tol_c) & ~hard
        cap = (w >= u - tol_c) & ~lo & ~hard
        nt = (np.abs(d) <= tol_c) & ~lo & ~cap & ~hard
        cash_lo, cash_hi = L["w0"] <= tol_c, L["w0"] >= inp.wbar0 - tol_c
        B = (np.abs(self.S @ w - inp.sbar) <= tol_c) if len(self.S) else np.zeros(0, bool)
        sgn = np.sign(d)
        nS = len(self.S)
        for _r in range(rounds):
            fixed = lo | cap | nt | hard
            free = ~fixed
            w = w.copy()
            w[lo], w[cap] = 0.0, u[cap]
            w[nt | hard] = wp[nt | hard]
            cash_bound = cash_lo or cash_hi
            w0_fix = 0.0 if cash_lo else inp.wbar0
            Bi = np.where(B)[0]
            rows = ([np.ones(self.N)] if cash_bound else []) + [self.S[j] for j in Bi]
            E = np.array(rows).reshape(len(rows), self.N)[:, free]
            nF, nE = free.sum(), E.shape[0]
            lam = np.zeros(nE)
            moved = False
            for it in range(iters):
                dF = w[free] - wp[free]
                gF = kap * (c[free] * sgn[free] + 1.5 * k[free] * np.sqrt(np.abs(dF)) * sgn[free])
                if not np.all(np.isfinite(w)):
                    L["polish_fail"] = "non-finite weights"; return
                if np.any(dF == 0):           # a free stock landed exactly on w+: move it to the no-trade set
                    nt[np.where(free)[0][dF == 0]] = True
                    moved = True
                    break
                hF = kap * 0.75 * k[free] / np.sqrt(np.abs(dF))
                r_stat = mu[free] - g * (Sig[free] @ w) - gF
                if it == 0 and nE:
                    lam = np.linalg.lstsq(E.T, r_stat, rcond=None)[0]
                res_s = r_stat - E.T @ lam
                res_e = np.array(([1.0 - w0_fix - w.sum()] if cash_bound else []) + list(inp.sbar - self.S[Bi] @ w))
                if max(np.abs(res_s).max(initial=0), np.abs(res_e).max(initial=0)) < 1e-12:
                    break
                J = np.block([[-(g * Sig[np.ix_(free, free)] + np.diag(hF)), -E.T], [-E, np.zeros((nE, nE))]])
                step = np.linalg.lstsq(J, -np.concatenate([res_s, res_e]), rcond=None)[0]
                dw = step[:nF]
                # damping: keep every free trade on its side of zero
                if not np.all(np.isfinite(step)):
                    L["polish_fail"] = "non-finite Newton step"; return
                cross = (np.sign(dF + dw) != sgn[free]) & (dw != 0)
                alpha = 1.0
                if cross.any():
                    alpha = min(1.0, 0.9 * np.min(np.abs(dF[cross]) / np.abs(dw[cross])))
                    if alpha < 1e-6:          # a trade is shrinking to zero: fix it in the no-trade set
                        idx = np.where(free)[0][cross][np.argmin(np.abs(dF[cross]) / np.abs(dw[cross]))]
                        nt[idx], moved = True, True
                        break
                w[free] += alpha * dw
                lam = lam + alpha * step[nF:]
            else:
                L["polish_fail"] = "no convergence"; return
            if moved:
                continue
            # primal checks: free stocks inside bounds, cash and sector caps
            out_lo = free & (w <= 0)
            out_hi = free & (w >= u)
            if out_lo.any() or out_hi.any():
                lo |= out_lo; cap |= out_hi
                continue
            nu = lam[0] if cash_bound else 0.0
            eta = lam[1:] if cash_bound else lam
            w0 = w0_fix if cash_bound else 1.0 - w.sum()
            if w0 < -1e-12:
                cash_lo = True; continue
            if w0 > inp.wbar0 + 1e-12:
                cash_hi = True; continue
            if nS:
                over = (~B) & (self.S @ w > inp.sbar + 1e-12)
                if over.any():
                    B |= over; continue
            # dual checks
            if cash_lo and nu < -1e-10 or cash_hi and nu > 1e-10:
                cash_lo = cash_hi = False; continue
            if (eta < -1e-10).any():
                B[Bi[eta < -1e-10]] = False; continue
            xi = mu - g * (Sig @ w) - nu - (self.S[Bi].T @ eta if len(Bi) else 0.0)
            dd = w - wp
            gfix = kap * (c * np.sign(dd) + 1.5 * k * np.sqrt(np.abs(dd)) * np.sign(dd))
            want_buy = np.zeros(self.N, bool)
            want_sell = np.zeros(self.N, bool)
            m = lo & (dd != 0); want_buy |= m & (xi - gfix > 1e-10)
            m = lo & (dd == 0); want_buy |= m & (xi > kap * c + 1e-10)
            m = cap & (dd != 0); want_sell |= m & (xi - gfix < -1e-10)
            m = cap & (dd == 0); want_sell |= m & (xi < -kap * c - 1e-10)
            want_buy |= nt & (xi > kap * c + 1e-10)
            want_sell |= nt & (xi < -kap * c - 1e-10)
            rel = want_buy | want_sell
            if rel.any():
                # release, starting from the trade size implied by the stock's own marginal condition
                for i in np.where(rel)[0]:
                    s_ = 1.0 if want_buy[i] else -1.0
                    base = w[i]
                    gap = abs(xi[i] - (gfix[i] if dd[i] != 0 else s_ * kap * c[i]))
                    step_i = max((gap / (1.5 * kap * k[i] + 1e-12)) ** 2, 1e-10) if k[i] > 0 else 1e-6
                    new = np.clip(base + s_ * min(step_i, 1e-3), 1e-12, u[i] - 1e-12)
                    if (new - wp[i]) == 0:
                        new += s_ * 1e-12
                    w[i] = new
                    sgn[i] = np.sign(w[i] - wp[i])
                lo &= ~rel; cap &= ~rel; nt &= ~rel
                continue
            # free stocks keep their sign
            sgn = np.where(free, np.sign(w - wp), sgn)
            mult = np.zeros(self.N)
            m = lo & (dd != 0); mult[m] = (gfix - xi)[m]
            m = lo & (dd == 0); mult[m] = (kap * c - xi)[m]
            m = cap & (dd != 0); mult[m] = (xi - gfix)[m]
            m = cap & (dd == 0); mult[m] = (xi + kap * c)[m]
            edge = np.zeros(self.N); edge[nt] = (kap * c - np.abs(xi))[nt]
            L.update(w=w, w0=float(w0), polished=True, free=free, cash_bound=cash_bound, B=B.copy(), eta=eta,
                     nu=nu, mult=mult, edge=edge, lo=lo.copy(), cap=cap.copy(), nt=nt.copy(), polish_rounds=_r + 1)
            L.pop("polish_fail", None)
            return
        L["polish_fail"] = "active set did not settle"

    # ------------------------------------------------------------------ active set and gradients
    def active_set(self, tol: float = TOL):
        L = self.last
        if L.get("polished") and tol == TOL:
            free = L["free"]
            rows = [np.ones(free.sum())] if L["cash_bound"] else []
            if len(self.S):
                rows += [r[free] for r in self.S[L["B"]] if r[free].any()]
            return free, np.array(rows).reshape(len(rows), free.sum())
        w, d = L["w"], L["w"] - L["wplus"]
        u = self.inp.u
        inside = w < u - tol
        if self.slack:      # above the cap with positive slack: the cap is soft there (multiplier = penalty)
            inside |= w > u + tol
        free = (w > tol) & inside & (np.abs(d) > tol) & ~self.fixed
        cash_free = tol < L["w0"] < self.inp.wbar0 - tol
        rows = [] if cash_free else [np.ones(free.sum())]
        if len(self.S):
            bind = np.abs(self.S @ w - self.inp.sbar) < tol
            for r in self.S[bind]:
                rf = r[free]
                if rf.any():
                    rows.append(rf)
        E = np.array(rows).reshape(len(rows), free.sum())
        return free, E

    def _kkt(self, tol: float = TOL):
        L = self.last
        free, E = self.active_set(tol)
        d = L["w"] - L["wplus"]
        H = 0.75 * self.inp.kappa * self.inp.k_imp[free] * np.abs(d[free]) ** -0.5
        nF, mE = free.sum(), E.shape[0]
        K = np.block([[L["gamma"] * self.inp.Sigma[np.ix_(free, free)] + np.diag(H), E.T],
                      [E, np.zeros((mE, mE))]])
        return free, K, nF, mE

    def jvp(self, dmu, tol: float = TOL):
        free, K, nF, mE = self._kkt(tol)
        out = np.zeros(self.N)
        if nF:
            rhs = np.concatenate([np.asarray(dmu)[free], np.zeros(mE)])
            try:
                x = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(K, rhs, rcond=None)[0]
            out[free] = x[:nF]
        return out

    vjp = jvp   # K is symmetric

    # ------------------------------------------------------------------ gradients w.r.t. mu and w+
    def _sets(self, tol: float = TOL):
        """Free stocks, followers (no-trade and suspended: w = w+, so dw = dw+) and active rows."""
        L = self.last
        free, E = self.active_set(tol)
        if L.get("polished") and tol == TOL:
            follow = L["nt"] | self.fixed
        else:
            w, d = L["w"], L["w"] - L["wplus"]
            u = self.inp.u
            follow = ((np.abs(d) <= tol) & (w > tol) & (w < u - tol)) | self.fixed
        follow = follow & ~free
        rows = []
        cash_bound = L["cash_bound"] if L.get("polished") and tol == TOL else not (tol < L["w0"] < self.inp.wbar0 - tol)
        if cash_bound:
            rows.append(np.ones(self.N))
        if len(self.S):
            B = L["B"] if L.get("polished") and tol == TOL else np.abs(self.S @ L["w"] - self.inp.sbar) < tol
            rows += [r for r in self.S[B] if r[free].any()]
        Rfull = np.array(rows).reshape(len(rows), self.N)
        return free, follow, Rfull

    def _K(self, free, Rfull):
        L = self.last
        d = L["w"] - L["wplus"]
        H = 0.75 * self.inp.kappa * self.inp.k_imp[free] * np.abs(d[free]) ** -0.5
        E = Rfull[:, free]
        mE = E.shape[0]
        K = np.block([[L["gamma"] * self.inp.Sigma[np.ix_(free, free)] + np.diag(H), E.T], [E, np.zeros((mE, mE))]])
        return K, H

    def jvp_full(self, dmu, dwp, tol: float = TOL):
        """dw for perturbations of mu and w+ (exact sequential training)."""
        free, follow, R = self._sets(tol)
        dmu, dwp = np.asarray(dmu, float), np.asarray(dwp, float)
        out = np.zeros(self.N)
        out[follow] = dwp[follow]
        if free.any():
            K, H = self._K(free, R)
            g = self.last["gamma"]
            rhs_w = dmu[free] + H * dwp[free] - g * self.inp.Sigma[np.ix_(free, follow)] @ dwp[follow]
            rhs_e = -R[:, follow] @ dwp[follow]
            x = np.linalg.lstsq(K, np.concatenate([rhs_w, rhs_e]), rcond=None)[0]
            out[free] = x[:free.sum()]
        return out

    def vjp_full(self, gw, tol: float = TOL):
        """(dL/dmu, dL/dw+) from dL/dw."""
        free, follow, R = self._sets(tol)
        gw = np.asarray(gw, float)
        gmu, gwp = np.zeros(self.N), np.zeros(self.N)
        gwp[follow] = gw[follow]
        if free.any():
            K, H = self._K(free, R)
            nF = free.sum()
            try:
                y = np.linalg.solve(K, np.concatenate([gw[free], np.zeros(R.shape[0])]))
            except np.linalg.LinAlgError:
                y = np.linalg.lstsq(K, np.concatenate([gw[free], np.zeros(R.shape[0])]), rcond=None)[0]
            yw, yl = y[:nF], y[nF:]
            gmu[free] = yw
            gwp[free] = H * yw
            g = self.last["gamma"]
            gwp[follow] += -g * self.inp.Sigma[np.ix_(follow, free)] @ yw - R[:, follow].T @ yl
        return gmu, gwp

    def diagnostics(self, tol: float = TOL) -> dict:
        """Active-set counts and degeneracy (active constraint with multiplier below 1e-8, or a
        no-trade stock whose cost subgradient sits at the edge of its interval)."""
        L = self.last
        w, d = L["w"], L["w"] - L["wplus"]
        u = self.inp.u
        lo = w <= tol
        cap = (w >= u - tol) & ((w <= u + tol) if self.slack else True)
        nt = (np.abs(d) <= tol) & ~lo & ~cap
        lam_lo = np.asarray(self.cons[3].dual_value)
        lam_up = np.asarray(self.cons[6].dual_value)
        gsub = np.asarray(self.cons[4].dual_value) - np.asarray(self.cons[5].dual_value)
        degen = int(((lam_lo < 1e-8) & lo & (np.abs(d) > tol)).sum() + ((lam_up < 1e-8) & cap & (np.abs(d) > tol)).sum()
                    + ((self.inp.c_lin - np.abs(gsub)) < 1e-8)[nt].sum())
        if L.get("polished"):
            lo, cap, nt = L["lo"], L["cap"], L["nt"]
            act = lo | cap
            degen = int((L["mult"][act] < 1e-8).sum() + (L["edge"][nt] < 1e-8).sum()
                        + (np.asarray(L["eta"]) < 1e-8).sum() + (L["cash_bound"] and abs(L["nu"]) < 1e-8))
        free, E = self.active_set(tol)
        out = dict(n=self.N, polished=bool(L.get("polished")), n_free=int(free.sum()), n_zero=int(lo.sum()), n_cap=int(cap.sum()), n_notrade=int(nt.sum()),
                   n_active_rows=int(E.shape[0]), degenerate=degen, cash=L["w0"], slack=bool(self.slack))
        if self.slack:
            out["slack_used"] = float(np.sum(self._su.value) + (np.sum(self._ss.value) if hasattr(self, "_ss") else 0.0))
        return out


# ---------------------------------------------------------------------------- PyTorch wrapper
def torch_layer():
    """Return a function f(layer, mu_tensor, wplus, gamma) -> w tensor whose backward pass is the
    active-set vector-Jacobian product."""
    import torch

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, mu, layer, wplus, gamma):
            w, _ = layer.solve(mu.detach().cpu().double().numpy(), wplus, gamma)
            ctx.layer, ctx.state = layer, dict(layer.last)
            return torch.as_tensor(w, dtype=mu.dtype, device=mu.device)

        @staticmethod
        def backward(ctx, gw):
            saved, ctx.layer.last = ctx.layer.last, ctx.state
            g = ctx.layer.vjp(gw.detach().cpu().double().numpy())
            ctx.layer.last = saved
            return torch.as_tensor(g, dtype=gw.dtype, device=gw.device), None, None, None

    return _Fn.apply


def torch_layer_full():
    """f(layer, mu_tensor, wplus_tensor, gamma) -> w tensor, differentiable in mu and w+."""
    import torch

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, mu, wplus, layer, gamma):
            w, _ = layer.solve(mu.detach().cpu().double().numpy(), wplus.detach().cpu().double().numpy(), gamma)
            ctx.layer, ctx.state = layer, dict(layer.last)
            return torch.as_tensor(w, dtype=mu.dtype, device=mu.device)

        @staticmethod
        def backward(ctx, gw):
            saved, ctx.layer.last = ctx.layer.last, ctx.state
            gmu, gwp = ctx.layer.vjp_full(gw.detach().cpu().double().numpy())
            ctx.layer.last = saved
            return (torch.as_tensor(gmu, dtype=gw.dtype, device=gw.device),
                    torch.as_tensor(gwp, dtype=gw.dtype, device=gw.device), None, None)

    return _Fn.apply
