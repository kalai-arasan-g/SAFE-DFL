"""Training (methodology Section 10).

Stage 1: the predictor is fitted on the forecast-fit loss alone (Adam 1e-3, mini-batches of 12
months, early stopping on validation rank-normalised correlation, patience 20).

Stage 2 (exact sequential version): for a block of L_e + L_s months, the portfolio entering the
block is taken from the stored path and moved by an L_b-month burn-in (no gradients); then the
block is rolled forward month by month with gradients flowing through the forecasts AND through
the turnover reference w+ (which depends on last month's decision). Loss:
    lambda_F L_fit + lambda_D L_dec + lambda_E L_Euler + lambda_S L_SR,
with the decision term as the anchor: its weight is fixed at 1 and it is scaled by the typical
size of the block's monthly portfolio return (its Stage-1 value is close to zero and cannot serve
as a scale). The fit and pricing terms are divided by their Stage-1 values and their weights are
set by gradient-norm balancing against the decision term (weight = |grad L_dec| / |grad L_j| on the
output layers, smoothed and bounded in [0.1, 10]); lambda_E from the tuning grid multiplies the
balanced weight of the pricing term; the Sharpe cap has a fixed weight lambda_S. A negative SDF
coefficient b is set to zero (see losses.sdf_b). The SDF coefficient
b is recomputed every step (detached); Newey-West standard errors are frozen within each epoch,
computed from the stored path. The stored path is recomputed at the end of every epoch.
"""
from __future__ import annotations

import copy
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import DUST, Backtest
from .layer import torch_layer_full
from .losses import b_value, euler, fit_loss, fit_terms, frozen_se, nw_lags, rnc, sharpe_cap, utility
from .predictor import MLP, Ensemble


# ============================================================================ Stage 1
def _month_loss(model, md, t, alpha):
    d = md[t]
    mu = model(torch.as_tensor(d.X))
    return fit_terms(mu, d.y)


def evaluate_fit(model, md, months):
    model.eval()
    out = []
    with torch.no_grad():
        for t in months:
            d = md[t]
            ok = np.isfinite(d.y)
            mu = model(torch.as_tensor(d.X)).numpy()
            r = float(rnc(torch.as_tensor(mu[ok], dtype=torch.float64), torch.as_tensor(d.y[ok])))
            ric = float(pd.Series(mu[ok]).corr(pd.Series(d.y[ok]), method="spearman"))
            out.append((t, r, ric, float(np.std(mu))))
    return pd.DataFrame(out, columns=["month", "rnc", "rank_ic", "forecast_sd"]).set_index("month")


def stage1(md, train_months, val_months, n_in, seeds=(0, 1, 2, 3, 4), wd=1e-4, lr=1e-3, batch=12,
           max_epochs=300, patience=20, alpha=0.1, log=print):
    members, hist = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = MLP(n_in)
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
        best, best_state, bad = -np.inf, None, 0
        for ep in range(max_epochs):
            m.train()
            order = rng.permutation(len(train_months))
            for i in range(0, len(order), batch):
                pairs = [_month_loss(m, md, train_months[j], alpha) for j in order[i:i + batch]]
                loss, _, _ = fit_loss(pairs, alpha)
                opt.zero_grad(); loss.backward(); opt.step()
            v = evaluate_fit(m, md, val_months)["rnc"].mean()
            hist.append(dict(seed=seed, epoch=ep, val_rnc=v))
            if v > best + 1e-6:
                best, best_state, bad = v, copy.deepcopy(m.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(best_state)
        members.append(m)
        log(f"  seed {seed}: best validation RNC {best:.4f} after {ep + 1 - bad} epochs")
    return Ensemble(members), pd.DataFrame(hist)


# ============================================================================ helpers
def _fwd(model, d):
    """Forecasts for one month; a scaled ensemble centres its scale on the portfolio universe."""
    if isinstance(model, Ensemble):
        return model(torch.as_tensor(d.X), center_idx=d.P_idx)
    return model(torch.as_tensor(d.X))


def mu_dict(model, md, months):
    model.eval()
    with torch.no_grad():
        return {t: _fwd(model, md[t]).double().numpy()[md[t].P_idx] for t in months}


def ew_start(md, t):
    s = md[t].P_sids
    return dict(w=pd.Series(1.0 / len(s), index=s), w0=0.0, prev_t=None)


def burnin_test(model, md, bt: Backtest, months, gamma, Lbs=(6, 12, 24), n_blocks=20, seed=0):
    """Distance between the portfolio after an L_b-month burn-in from an equal-weighted start and
    the full historical roll-forward of the same parameters (Section 10.2). The equal-weighted start
    is the worst case for a stored path computed with other parameters."""
    mu = mu_dict(model, md, months)
    full, W = bt.run(mu, gamma, months, keep_weights=True, start=ew_start(md, months[0]))
    turn = float(full["turnover"].iloc[12:].mean())
    rng = np.random.default_rng(seed)
    lo = max(Lbs) + 1
    taus = rng.choice(np.arange(lo, len(months)), size=min(n_blocks, len(months) - lo), replace=False)
    rows = []
    for tau in taus:
        wf = W[months[tau - 1]]["w"]
        for Lb in Lbs:
            burn = months[tau - Lb:tau]
            _, Wb = bt.run(mu, gamma, burn, keep_weights=True, start=ew_start(md, burn[0]))
            wb = Wb[burn[-1]]["w"]
            idx = wf.index.union(wb.index)
            dist = 0.5 * float((wf.reindex(idx, fill_value=0) - wb.reindex(idx, fill_value=0)).abs().sum())
            rows.append(dict(tau=str(months[tau]), Lb=Lb, distance=dist))
    tab = pd.DataFrame(rows)
    med = tab.groupby("Lb")["distance"].median()
    ok = [Lb for Lb in Lbs if med[Lb] < 0.02 and med[Lb] < turn / 5]
    choice = min(ok) if ok else "full"
    return choice, med, turn, tab


# ============================================================================ Stage 2
class Stage2:
    def __init__(self, model: Ensemble, md, bt: Backtest, train_months, val_months, testR: pd.DataFrame,
                 gamma: float, Lb, Le: int = 36, Ls: int | None = None, lam_E: float = 0.3, lam_S: float = 1.0,
                 wd: float = 1e-4, lr: float = 3e-4, clip: float = 1.0, alpha: float = 0.1, h: float = 1.0,
                 gradnorm: bool = True, seed: int = 0, b_floor: bool = True, w_bounds=(0.1, 10.0),
                 b_prior=(0.005, float("inf")), starts_per_epoch: int | None = None, smooth: int = 1, min_starts: int = 12,
                 trainable: str = "all", l2sp: float = 0.0, lam_F: float = 1.0, log=print):
        self.model, self.md, self.bt = model, md, bt
        if trainable == "last":
            # v3: only the members' output layers (and the forecast scale, if learned) are trained
            keep = {id(q) for q in model.last_layer_params()}
            for n_, q in model.named_parameters():
                if n_ != "log_scale":
                    q.requires_grad_(id(q) in keep)
        elif trainable != "all":
            raise ValueError(f"trainable must be 'all' or 'last', not {trainable!r}")
        # L2-SP: penalise distance from the starting (Stage 1) weights rather than from zero
        self.anchor = [(q, q.detach().clone()) for n_, q in model.named_parameters()
                       if n_ != "log_scale" and q.requires_grad] if l2sp > 0 else []
        self.months = [t for t in train_months if t in bt.sigmas]
        self.val = [t for t in val_months if t in bt.sigmas]
        self.testR = testR
        self.gamma = gamma
        self.Lb, self.Le = Lb, Le
        n = len(self.months)
        Ls_given = Ls

        def layout(lb):
            lb_n = 0 if lb == "full" else lb
            ls = Ls_given if Ls_given is not None else (36 if n >= lb_n + Le + 36 + 11 else 24)
            return ls, n < lb_n + Le + ls + 11, list(range(lb_n, n - (Le + ls) + 1))

        Ls, self.flag_short, self.starts = layout(Lb)
        self.Lb_switched = False
        if Lb != "full" and len(self.starts) < min_starts:
            # a burn-in taken from the training months themselves would leave too few block starts:
            # roll forward from the start of the training period instead (cheap when training is short)
            log(f"burn-in of {Lb} months leaves {len(self.starts)} block starts (< {min_starts}): using a full roll-forward")
            Lb, self.Lb_switched = "full", True
            Ls, self.flag_short, self.starts = layout(Lb)
        if not self.starts:
            raise ValueError(f"no block starts: {n} training months are fewer than the {Le + Ls} months one block needs")
        self.Lb = Lb
        self.Ls = Ls
        self.cfg = dict(Lb=Lb, Le=Le, Ls=Ls, lam_E=lam_E, lam_S=lam_S, wd=wd, lr=lr, clip=clip, alpha=alpha, h=h,
                        gradnorm=gradnorm, seed=seed, b_floor=b_floor, w_bounds=tuple(w_bounds),
                        b_prior=tuple(b_prior) if b_prior is not None else None, version=3,
                        starts_per_epoch=starts_per_epoch, smooth=smooth, trainable=trainable, l2sp=l2sp)
        if lam_F != 1.0:                 # SAFE-DFL / D-E2E: weight of the forecast-fit term (0 = decision loss only)
            self.cfg["lam_F"] = float(lam_F)
        net = [q for n_, q in model.named_parameters() if n_ != "log_scale" and q.requires_grad]
        groups = [dict(params=net, weight_decay=wd)]
        if getattr(model, "log_scale", None) is not None and model.log_scale.requires_grad:
            groups.append(dict(params=[model.log_scale], weight_decay=0.0))   # no shrinkage on the scale
        self.opt = torch.optim.Adam(groups, lr=lr)
        self.gn = {"F": 1.0, "D": 1.0, "E": 1.0}
        self.log = log
        self.layer_fn = torch_layer_full()
        # constant month inputs for the portfolio part
        self.ret = {t: bt.P[t].loc[md[t].P_sids, "ret_next"].fillna(0.0).values for t in self.months + self.val}
        self.rf = {t: float(bt.P[t]["rf_next"].iloc[0]) for t in self.months + self.val}
        self.ex = {}
        for t in self.months + self.val:
            e = bt.P[t].loc[md[t].P_sids, "exret_next"].values
            self.ex[t] = np.where(np.isfinite(e), e, -self.rf[t])
        self.steps, self.epochs = [], []
        self.epoch = 0
        self.best_val, self.best_state, self.bad = -np.inf, None, 0
        self.val_hist, self.best_epoch = [], 0
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

    # -------------------------------------------------------------- no-gradient rollouts
    def roll_train(self):
        mu = mu_dict(self.model, self.md, self.months)
        path, W = self.bt.run(mu, self.gamma, self.months, keep_weights=True, start=ew_start(self.md, self.months[0]))
        self.path, self.W = path, W
        return path

    def evaluate_val(self):
        mu = mu_dict(self.model, self.md, self.val)
        last = self.months[-1]
        start = dict(w=self.W[last]["w"][self.W[last]["w"] > DUST], w0=self.W[last]["w0"], prev_t=last)
        path, _ = self.bt.run(mu, self.gamma, self.val, start=start)
        r = path["r_net"].values
        return dict(utility=float(r.mean() - 0.5 * self.gamma * r.var()), sharpe=float(np.sqrt(12) * r.mean() / r.std()),
                    mean_ann=float(12 * r.mean()), vol_ann=float(np.sqrt(12) * r.std()),
                    turnover=float(path["turnover"].mean()), cost_bp=float(1e4 * path["cost"].mean())), path

    # -------------------------------------------------------------- normalisers and frozen errors
    def block_months(self, tau):
        return self.months[tau:tau + self.Le + self.Ls]

    def freeze_se(self):
        r = self.path["r_net"]
        self.se = {}
        for tau in self.starts:
            bm = self.block_months(tau)
            rr = r.loc[bm].values
            R = self.testR.loc[bm[self.Le:]].values
            self.se[tau] = frozen_se(rr[:self.Le], rr[self.Le:], R, self.cfg["b_floor"], self.cfg["b_prior"])

    def normalisers(self):
        r = self.path["r_net"]
        F = []
        with torch.no_grad():
            self.model.eval()
            pairs = [_month_loss(self.model, self.md, t, self.cfg["alpha"]) for t in self.months]
            F = float(fit_loss(pairs, self.cfg["alpha"])[0])
        D, E = [], []
        for tau in self.starts:
            rr = torch.as_tensor(r.loc[self.block_months(tau)].values)
            D.append(float(rr.std()))                     # scale of monthly portfolio returns
            R = self.testR.loc[self.block_months(tau)[self.Le:]].values
            le, *_ = euler(rr[:self.Le], rr[self.Le:], R, self.se[tau], self.cfg["b_floor"], self.cfg["b_prior"])
            if le is not None:
                E.append(float(le))
        self.norm = {"F": max(abs(F), 1e-6), "D": max(abs(np.mean(D)), 1e-6),
                     "E": max(abs(np.mean(E)) if E else 1.0, 1e-6), "S": 0.25}
        return self.norm

    # -------------------------------------------------------------- one training step
    def _start_state(self, tau):
        if self.Lb == "full":
            burn, start = self.months[:tau], ew_start(self.md, self.months[0])
        else:
            burn = self.months[tau - self.Lb:tau]
            k = tau - self.Lb - 1
            if k >= 0:
                tk = self.months[k]
                w = self.W[tk]["w"]
                start = dict(w=w[w > DUST], w0=self.W[tk]["w0"], prev_t=tk)
            else:
                start = ew_start(self.md, (burn or self.months[tau:])[0])
        if len(burn):
            mu = mu_dict(self.model, self.md, burn)
            _, Wb = self.bt.run(mu, self.gamma, burn, keep_weights=True, start=start)
            last = burn[-1]
            w = Wb[last]["w"]
            return dict(w=w[w > DUST], w0=Wb[last]["w0"], prev_t=last)
        return start

    def forward_block(self, tau, st=None, train_mode: bool = True):
        """Roll the block forward with gradients; returns (net returns, fit pairs, block months)."""
        if st is None:
            st = self._start_state(tau)
        self.model.train(train_mode)
        bm = self.block_months(tau)
        prev_sids = list(st["w"].index)
        w_prev = torch.as_tensor(st["w"].values, dtype=torch.float64)
        prev_t = st["prev_t"]
        r_list, pairs, mus = [], [], []
        for j, t in enumerate(bm):
            d = self.md[t]
            mu_U = _fwd(self.model, d)
            pairs.append(fit_terms(mu_U, d.y))
            mu_P = mu_U[torch.as_tensor(d.P_idx)].double()
            mus.append(mu_P.detach().numpy())
            cur = d.P_sids
            pos = {s: i for i, s in enumerate(cur)}
            if prev_t is None:              # equal-weighted start: given weights are w+ itself
                wp_all = w_prev
            else:
                Rp = torch.as_tensor(self.bt.P[prev_t].loc[prev_sids, "ret_next"].fillna(0.0).values)
                w0p = 1.0 - w_prev.sum()
                gross = w0p * self.rf[prev_t] + (w_prev * Rp).sum()
                wp_all = w_prev * (1 + Rp) / (1 + gross)
            idx = np.array([pos.get(s, -1) for s in prev_sids], dtype=int)
            keep = idx >= 0
            wplus = torch.zeros(len(cur), dtype=torch.float64)
            if keep.any():
                wplus = wplus.index_add(0, torch.as_tensor(idx[keep]), wp_all[torch.as_tensor(keep)])
            exit_cost = torch.zeros((), dtype=torch.float64)
            if (~keep).any():
                ce, ke = self.bt.coefficients([s for s, k in zip(prev_sids, keep) if not k], t)
                dx = wp_all[torch.as_tensor(~keep)].abs()
                exit_cost = (torch.as_tensor(ce) * dx + torch.as_tensor(ke) * dx ** 1.5).sum()
            L = self.bt.layer(t)
            w = self.layer_fn(mu_P, wplus, L, self.gamma)
            dd = (w - wplus).abs()
            cost = (torch.as_tensor(L.inp.c_lin) * dd + torch.as_tensor(L.inp.k_imp) * dd ** 1.5).sum()
            r_list.append(w @ torch.as_tensor(self.ex[t]) - cost - exit_cost)
            mask = (w.detach() > DUST)
            prev_sids = [s for s, m in zip(cur, mask.numpy()) if m]
            w_prev = w[mask]
            prev_t = t
        self._last_mu = mus
        return torch.stack(r_list), pairs, bm

    def step(self, tau):
        t0 = time.time()
        cfg = self.cfg
        st = self._start_state(tau)
        t_burn = time.time() - t0
        r, pairs, bm = self.forward_block(tau, st)
        t_fwd = time.time() - t0
        terms = {}
        terms["F"], rnc_v, hub_v = fit_loss(pairs, cfg["alpha"])
        terms["D"] = -utility(r, self.gamma)
        R_sc = self.testR.loc[bm[self.Le:]].values
        le, b, mM, negM, _ = euler(r[:self.Le], r[self.Le:], R_sc, self.se[tau], cfg["b_floor"], cfg["b_prior"])
        re = r[:self.Le].detach()
        b_raw = b_value(float(re.mean()), float((re ** 2).mean()), self.Le, floor=False, prior=cfg["b_prior"])
        if le is not None and cfg["lam_E"] > 0:
            terms["E"] = le
        terms["S"] = sharpe_cap(r, cfg["h"])
        nt = {k: v / self.norm[k] for k, v in terms.items()}
        base = {"F": cfg.get("lam_F", 1.0), "D": 1.0, "E": cfg["lam_E"]}
        active = [k for k in ("F", "D", "E") if k in nt and base[k] > 0]
        gnorms = {}
        self.gn["D"] = 1.0                                   # anchor
        if cfg["gradnorm"]:
            params = self.model.last_layer_params()
            for k in active:
                g = torch.autograd.grad(nt[k], params, retain_graph=True, allow_unused=True)
                gnorms[k] = float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))
            lo, hi = cfg["w_bounds"]
            for k in active:
                if k != "D":
                    target = min(max(gnorms["D"] / max(gnorms[k], 1e-12), lo), hi)
                    self.gn[k] = 0.9 * self.gn[k] + 0.1 * target
        loss = sum(self.gn[k] * base[k] * nt[k] for k in active) + cfg["lam_S"] * nt["S"]
        sp = sum(((q - q0) ** 2).sum() for q, q0 in self.anchor) if self.anchor else torch.zeros((), dtype=torch.float64)
        loss = loss + cfg.get("l2sp", 0.0) * sp
        self.opt.zero_grad()
        loss.backward()
        gtot = float(torch.nn.utils.clip_grad_norm_([q for q in self.model.parameters() if q.requires_grad], cfg["clip"]))
        self.opt.step()
        rv = r.detach().numpy()
        fsd = float(np.mean([np.std(p) for p in self._last_mu]))
        sr = math.sqrt(12) * abs(rv.mean()) / (rv.std() + 1e-12)
        rec = dict(epoch=self.epoch, tau=str(self.months[tau]), loss=float(loss), F=float(terms["F"]), D=float(terms["D"]),
                   E=float(le) if le is not None else np.nan, S=float(terms["S"]), rnc=float(rnc_v), utility=-float(terms["D"]),
                   sharpe=sr, cap_active=bool(sr > cfg["h"]), b=b, b_raw=b_raw, b_floored=b_raw < 0, mean_M=mM,
                   share_M_neg=negM, euler_dropped=le is None, forecast_sd=fsd,
                   grad_norm=gtot, l2sp_dist=float(sp), w_F=self.gn["F"], w_D=self.gn["D"], w_E=self.gn["E"],
                   **{f"gnorm_{k}": v for k, v in gnorms.items()},
                   t_burn=t_burn, t_forward=t_fwd - t_burn, t_backward=time.time() - t0 - t_fwd)
        self.steps.append(rec)
        return rec

    def _criterion(self):
        k = max(1, int(self.cfg["smooth"]))
        return float(np.mean(self.val_hist[-k:]))

    def _epoch_starts(self):
        n = self.cfg["starts_per_epoch"]
        if n is None or n >= len(self.starts):
            return self.rng.permutation(self.starts)
        return self.rng.choice(self.starts, size=n, replace=False)

    # -------------------------------------------------------------- epochs, checkpoints
    def state(self):
        return dict(model=self.model.state_dict(), opt=self.opt.state_dict(), gn=self.gn, epoch=self.epoch,
                    steps=self.steps, epochs=self.epochs, best_val=self.best_val, best_state=self.best_state,
                    bad=self.bad, norm=getattr(self, "norm", None), cfg=self.cfg, W=self.W, path=self.path,
                    val_hist=self.val_hist, best_epoch=self.best_epoch,
                    rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state())

    def save(self, path: Path):
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state(), tmp)
        tmp.replace(path)

    def load(self, path: Path) -> bool:
        if not Path(path).exists():
            return False
        s = torch.load(path, weights_only=False)
        if s["cfg"] != self.cfg:
            self.log("checkpoint has a different configuration: starting afresh")
            return False
        self.model.load_state_dict(s["model"]); self.opt.load_state_dict(s["opt"])
        self.gn, self.epoch, self.steps, self.epochs = s["gn"], s["epoch"], s["steps"], s["epochs"]
        self.best_val, self.best_state, self.bad, self.norm = s["best_val"], s["best_state"], s["bad"], s["norm"]
        self.W, self.path = s["W"], s["path"]
        self.val_hist, self.best_epoch = s.get("val_hist", []), s.get("best_epoch", 0)
        self.rng.bit_generator.state = s["rng"]; torch.set_rng_state(s["torch_rng"])
        return True

    def _scale(self):
        ls = getattr(self.model, "log_scale", None)
        return float(torch.exp(ls)) if ls is not None else 1.0

    def fit(self, max_epochs: int = 30, patience: int = 10, time_budget_min: float = 150.0, ckpt: Path | None = None):
        t_start = time.time()
        if ckpt is not None and self.load(ckpt):
            self.log(f"resumed from checkpoint at epoch {self.epoch} (best validation utility {self.best_val:.5f})")
        else:
            self.roll_train()
            self.freeze_se()
            self.normalisers()
            v, _ = self.evaluate_val()
            v["rnc"] = float(evaluate_fit(self.model, self.md, self.val)["rnc"].mean())
            self.val_hist = [v["utility"]]
            self.best_val, self.best_state, self.best_epoch = self._criterion(), copy.deepcopy(self.model.state_dict()), 0
            self.epochs.append(dict(epoch=0, **{f"val_{k}": x for k, x in v.items()},
                                    train_sharpe=float(np.sqrt(12) * self.path["r_net"].mean() / self.path["r_net"].std()), scale=self._scale()))
            self.log(f"epoch 0 (starting model, scale {self._scale():.2f}): validation utility {v['utility']:.5f}, Sharpe {v['sharpe']:.2f}")
        while self.epoch < max_epochs and self.bad < patience:
            if (time.time() - t_start) / 60 > time_budget_min:
                self.log("time budget reached: rerun the cell to continue from the checkpoint")
                return False
            self.epoch += 1
            te = time.time()
            self.freeze_se()
            for tau in self._epoch_starts():
                self.step(int(tau))
            self.roll_train()
            v, _ = self.evaluate_val()
            v["rnc"] = float(evaluate_fit(self.model, self.md, self.val)["rnc"].mean())
            st = pd.DataFrame([s for s in self.steps if s["epoch"] == self.epoch])
            rec = dict(epoch=self.epoch, **{f"val_{k}": x for k, x in v.items()},
                       train_sharpe=float(np.sqrt(12) * self.path["r_net"].mean() / self.path["r_net"].std()),
                       loss=st["loss"].mean(), cap_active_share=st["cap_active"].mean(), euler_dropped=int(st["euler_dropped"].sum()),
                       b_floored_share=float(st["b_floored"].mean()), forecast_sd=float(st["forecast_sd"].mean()),
                       train_rnc=float(st["rnc"].mean()),
                       w_F=self.gn["F"], w_D=self.gn["D"], w_E=self.gn["E"], scale=self._scale(), minutes=(time.time() - te) / 60)
            self.val_hist.append(v["utility"])
            crit = self._criterion()
            rec["criterion"] = crit
            if crit > self.best_val + 1e-7:
                self.best_val, self.best_state, self.bad = crit, copy.deepcopy(self.model.state_dict()), 0
                self.best_epoch = self.epoch
            else:
                self.bad += 1
            rec["best"] = self.bad == 0
            self.epochs.append(rec)
            self.log(f"epoch {self.epoch}: validation utility {v['utility']:.5f} (Sharpe {v['sharpe']:.2f}, turnover "
                     f"{v['turnover']:.3f}, RNC {v['rnc']:.3f}); train Sharpe {rec['train_sharpe']:.2f}, forecast sd "
                     f"{rec['forecast_sd']:.4f}, scale {rec['scale']:.2f}; weights F {self.gn['F']:.2f} E {self.gn['E']:.2f}; {rec['minutes']:.1f} min"
                     + ("  *best*" if rec["best"] else ""))
            if ckpt is not None:
                self.save(ckpt)
        return True
