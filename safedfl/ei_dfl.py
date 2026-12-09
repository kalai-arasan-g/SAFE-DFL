"""Version 4: meta-learned decision calibration.

Stage 1 is kept as it is. On top of its forecasts m_t (portfolio universe, one month) sits a small
calibration map with parameters theta:

    mu_i = c + 0.01 * a + exp(s0 + s_liq[l_i] + s_grp[g_i]) * (m_i - c),      c = mean_i m_i

l_i is the stock's liquidity tercile that month (3-month traded value) and g_i its sector group
(cap_group). With a = s_liq = s_grp = 0 and s0 = log(kappa) this is exactly the tuned two-stage model.

The meta-objective is what the earlier versions lacked: theta is learned only on OUT-OF-SAMPLE
forecasts. Inside the training years, Stage 1 is refitted walk-forward (expanding window, refit every
`step` months, early stopping on the window's last 12 months) and forecasts the next `step` months.
theta then maximises net utility of the sequential portfolio over those months through the
differentiable portfolio layer, optionally with the Euler pricing penalty (lam_E), and an L2 penalty
pulling theta toward its start (the tuned two-stage). Validation months are never used for fitting.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .backtest import DUST
from .data import build_month_data, feature_columns, period_months
from .layer import torch_layer_full
from .losses import euler, frozen_se, robust_utility, utility
from .predictor import MLP, Ensemble
from .train import ew_start, mu_dict, stage1

N_LIQ = 3


# ------------------------------------------------------------------------------------- features
def calib_group(g) -> str:
    """Calibration group of a stock. Stocks without a sector label carry their own cap group
    ('U:<id>', so that no sector cap binds them); for calibration they form ONE group, 'Unclassified'."""
    g = str(g)
    return "Unclassified" if g.startswith("U:") else g


def month_features(bt, t, sids, groups_index: dict):
    """Liquidity tercile (0 = least liquid) and sector-group index (-1 = unseen) for one month."""
    P = bt.P[t].loc[sids]
    liq = P["tv_3m"] if "tv_3m" in P.columns else pd.Series(np.nan, index=sids)
    if liq.isna().all():
        adv = bt.costs.reindex(pd.MultiIndex.from_arrays([list(sids), [t] * len(sids)]))["adv"].values
        liq = pd.Series(adv, index=sids)
    r = liq.rank(pct=True, method="average").fillna(0.5).values
    lq = np.minimum((r * N_LIQ).astype(int), N_LIQ - 1)
    g = np.asarray(bt.layer(t).inp.groups, dtype=object)
    gi = np.array([groups_index.get(calib_group(x), -1) for x in g], dtype=int)
    return lq, gi


class Calibrator(nn.Module):
    def __init__(self, n_groups: int, kappa: float):
        super().__init__()
        self.s0 = nn.Parameter(torch.tensor(math.log(kappa), dtype=torch.float64))
        self.a = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.s_liq = nn.Parameter(torch.zeros(N_LIQ, dtype=torch.float64))
        self.s_grp = nn.Parameter(torch.zeros(n_groups + 1, dtype=torch.float64))   # last slot: unseen group, kept at 0
        self.start = {k: v.detach().clone() for k, v in self.named_parameters()}

    def forward(self, m: torch.Tensor, lq: np.ndarray, gi: np.ndarray) -> torch.Tensor:
        c = m.mean()
        sg = self.s_grp[torch.as_tensor(np.where(gi < 0, len(self.s_grp) - 1, gi))]
        sg = torch.where(torch.as_tensor(gi < 0), torch.zeros_like(sg), sg)
        s = self.s0 + self.s_liq[torch.as_tensor(lq)] + sg
        return c + 0.01 * self.a + torch.exp(s) * (m - c)

    def penalty(self) -> torch.Tensor:
        return sum(((p - self.start[k]) ** 2).sum() for k, p in self.named_parameters())

    def as_dict(self, groups: list) -> dict:
        return dict(scale=float(torch.exp(self.s0)), a=float(self.a), s_liq=self.s_liq.detach().tolist(),
                    s_grp={g: float(v) for g, v in zip(groups, self.s_grp.detach().tolist())})


def apply_numpy(cal: Calibrator, mu: dict, feats: dict) -> dict:
    with torch.no_grad():
        return {t: cal(torch.as_tensor(m, dtype=torch.float64), *feats[t]).numpy() for t, m in mu.items()}


# ------------------------------------------------------------------------------------- OOS forecasts
def walk_forward_forecasts(panel, bt, train_all: list, s1: dict, init: int = 36, step: int = 12, log=print,
                           cache: Path | None = None) -> dict:
    """Out-of-sample Stage 1 forecasts for training months init.. (expanding window, refit every step).
    With cache, finished folds are kept, so an interrupted job continues where it stopped."""
    x_cols, z_cols = feature_columns(panel)
    out = {}
    if cache is not None and cache.exists():
        out = {pd.Period(k_, "M"): v for k_, v in pickle.load(open(cache, "rb")).items()}
    k = init
    while k < len(train_all):
        window, fc = train_all[:k], train_all[k:k + step]
        if any(t in out for t in fc) or not any(t in bt.sigmas for t in fc):
            k += step
            continue
        fit_m, es_m = window[:-12], window[-12:]
        md, _ = build_month_data(panel, bt.sigmas, window, x_cols, z_cols)
        t0 = time.time()
        model, _ = stage1(md, fit_m, es_m, md[window[0]].X.shape[1], seeds=tuple(s1["seeds"]), wd=s1["wd"],
                          max_epochs=s1["max_epochs"], patience=s1["patience"], log=lambda *a: None)
        fcr = [t for t in fc if t in bt.sigmas]
        out.update(mu_dict(model, md, fcr))
        if cache is not None:
            tmp = cache.with_suffix(".tmp")
            pickle.dump({str(k_): v for k_, v in out.items()}, open(tmp, "wb"))
            tmp.replace(cache)
        log(f"walk-forward Stage 1: trained to {window[-1]}, forecasts {fc[0]}..{fc[-1]} ({time.time() - t0:.0f}s)")
        k += step
    return out


# ------------------------------------------------------------------------------------- differentiable path
class PathRoller:
    """Sequential portfolio over given months with gradients w.r.t. the calibrated forecasts
    (same accounting as Stage2.forward_block: drift, exits at cost, impact costs, net excess return)."""

    def __init__(self, bt, months, gamma):
        self.bt, self.months, self.gamma = bt, list(months), gamma
        self.layer_fn = torch_layer_full()
        self.rf = {t: float(bt.P[t]["rf_next"].iloc[0]) for t in self.months}
        self.ex, self.sids = {}, {}
        for t in self.months:
            s = list(bt.sigmas[t][0])
            e = bt.P[t].loc[s, "exret_next"].values
            self.ex[t], self.sids[t] = np.where(np.isfinite(e), e, -self.rf[t]), s

    def run(self, mu_fn, start=None, myopic: bool = False):
        """myopic=True (ablation): the weights carried into the next month are detached, so the gradient
        ignores how today's decision changes tomorrow's starting weights and trading costs."""
        st = start or dict(w=pd.Series(1.0 / len(self.sids[self.months[0]]), index=self.sids[self.months[0]]), w0=0.0, prev_t=None)
        prev_sids = list(st["w"].index)
        w_prev = torch.as_tensor(st["w"].values, dtype=torch.float64)
        prev_t = st["prev_t"]
        r_list, to_list = [], []
        for t in self.months:
            cur = self.sids[t]
            mu_P = mu_fn(t)
            pos = {s: i for i, s in enumerate(cur)}
            if prev_t is None:
                wp_all = w_prev
            else:
                Rp = torch.as_tensor(self.bt.P[prev_t].loc[prev_sids, "ret_next"].fillna(0.0).values)
                gross = (1.0 - w_prev.sum()) * self.rf[prev_t] + (w_prev * Rp).sum()
                wp_all = w_prev * (1 + Rp) / (1 + gross)
            idx = np.array([pos.get(s, -1) for s in prev_sids], dtype=int)
            keep = idx >= 0
            wplus = torch.zeros(len(cur), dtype=torch.float64)
            if keep.any():
                wplus = wplus.index_add(0, torch.as_tensor(idx[keep]), wp_all[torch.as_tensor(keep)])
            exit_cost = torch.zeros((), dtype=torch.float64)
            exit_to = torch.zeros((), dtype=torch.float64)
            if (~keep).any():
                ce, ke = self.bt.coefficients([s for s, k_ in zip(prev_sids, keep) if not k_], t)
                dx = wp_all[torch.as_tensor(~keep)].abs()
                exit_cost = (torch.as_tensor(ce) * dx + torch.as_tensor(ke) * dx ** 1.5).sum()
                exit_to = dx.sum()
            L = self.bt.layer(t)
            w = self.layer_fn(mu_P, wplus, L, self.gamma)
            dd = (w - wplus).abs()
            cost = (torch.as_tensor(L.inp.c_lin) * dd + torch.as_tensor(L.inp.k_imp) * dd ** 1.5).sum()
            r_list.append(w @ torch.as_tensor(self.ex[t]) - cost - exit_cost)
            to_list.append(dd.sum() + exit_to)
            mask = (w.detach() > DUST).numpy()
            prev_sids = [s for s, m_ in zip(cur, mask) if m_]
            w_prev = (w.detach() if myopic else w)[torch.as_tensor(mask)]
            prev_t = t
        self.last_turnover = torch.stack(to_list)      # monthly turnover of the same path (for the turnover penalty)
        return torch.stack(r_list)


# ------------------------------------------------------------------------------------- learning theta
def learn_theta(bt, mu_oos: dict, feats: dict, groups: list, kappa: float, gamma: float, testR: pd.DataFrame | None,
                lam_E: float = 0.0, ridge: float = 0.1, iters: int = 60, lr: float = 0.05, burn: int = 6,
                b_prior=(0.005, float("inf")), objective: str = "utility", nu: float = 3.0, log=print,
                freeze=(), myopic: bool = False, start_kappa: float | None = None, penalty: str = "euler"):
    """Ablation options (defaults = the main EI-DFL benchmark): freeze lists calibration terms kept at their start
    ('s_liq', 's_grp', 'a'); myopic cuts the gradient through the carried weights; start_kappa starts (and centres
    the ridge) at another scale instead of the tuned two-stage scale kappa.
    penalty (control experiment): 'euler' (the proposed method) or a plain replacement with the same weight
    lam_E and the same normalisation by its start value: 'variance' (variance of the net return path) or
    'turnover' (mean monthly turnover of the path)."""
    if penalty not in ("euler", "variance", "turnover"):
        raise ValueError(f"unknown penalty {penalty}")
    U_fn = (lambda r: robust_utility(r, gamma, nu)) if objective == "student_t" else (lambda r: utility(r, gamma))
    months = sorted(mu_oos)
    cal = Calibrator(len(groups), float(start_kappa) if start_kappa else kappa)
    for name in freeze:
        getattr(cal, name).requires_grad_(False)
    trainable = [p for p in cal.parameters() if p.requires_grad]
    roller = PathRoller(bt, months, gamma)
    mu_t = {t: torch.as_tensor(mu_oos[t], dtype=torch.float64) for t in months}

    def path():
        return roller.run(lambda t: cal(mu_t[t], *feats[t]), myopic=myopic)[burn:]

    use_E = lam_E > 0 and testR is not None and penalty == "euler"
    use_P = lam_E > 0 and penalty in ("variance", "turnover")

    def plain_pen(r):
        return r.var(unbiased=False) if penalty == "variance" else roller.last_turnover[burn:].mean()
    sm = months[burn:]
    R_sc = testR.loc[sm].values if use_E else None
    with torch.no_grad():
        r0 = path()
    U0 = max(abs(float(U_fn(r0))), 0.005)   # floor: a near-zero start must not swamp the ridge
    if use_E:
        se = frozen_se(r0.numpy(), r0.numpy(), R_sc, True, b_prior)
        e0 = euler(r0, r0, R_sc, se, True, b_prior)[0]
        E0 = float(e0) if e0 is not None else 1.0
    if use_P:
        with torch.no_grad():
            P0 = max(float(plain_pen(r0)), 1e-12)
    opt = torch.optim.Adam(trainable, lr=lr)
    hist = []
    for it in range(iters + 1):
        r = path()
        U = U_fn(r)
        loss = -U / U0 + ridge * cal.penalty()
        E = None
        if use_E:
            E = euler(r.detach(), r, R_sc, se, True, b_prior)[0]     # b is an estimate, held fixed (as in Stage 2)
            if E is not None:
                loss = loss + lam_E * E / E0
        if use_P:
            E = plain_pen(r)
            loss = loss + lam_E * E / P0
        rv = r.detach().numpy()
        hist.append(dict(iter=it, loss=float(loss), objective=float(U), utility=float(utility(r.detach(), gamma)), sharpe=float(np.sqrt(12) * rv.mean() / rv.std()),
                         euler=float(E) if E is not None else np.nan, penalty=float(cal.penalty()),
                         scale=float(torch.exp(cal.s0)), a=float(cal.a)))
        if it % 10 == 0:
            h = hist[-1]
            log(f"meta iter {it}: OOS utility {h['utility']:.5f} (Sharpe {h['sharpe']:.2f}), scale {h['scale']:.2f}, "
                f"euler {h['euler']:.3f}, penalty {h['penalty']:.4f}")
        if it == iters:
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        with torch.no_grad():
            cal.s_grp[-1].zero_()
    return cal, pd.DataFrame(hist)


# ------------------------------------------------------------------------------------- one design
def run_meta(ctx, design: dict, panel, bt, tp, common_dir: Path, out: Path, conf: dict, seed: int,
             forecast_months=(), log=print):
    """Drop-in replacement for run_stage2 (same output files: summary.json, mu.pkl, validation_path.csv)."""
    from .pipeline import carry, path_stats       # local import: pipeline imports this module
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        log(f"{out.name}: already finished")
        return 0
    common = json.loads((common_dir / "common.json").read_text())
    m4 = ctx.cfg["meta"]
    gamma, kappa = common["gamma"], common["kappa"]
    TRAIN_ALL = list(period_months(design, "train"))
    TRAIN = [t for t in TRAIN_ALL if t in bt.sigmas]
    VALID = [t for t in period_months(design, "valid") if t in bt.sigmas]

    # computed in the common step (shared by all configurations of one design); recomputed here only if missing
    mu_oos = walk_forward_forecasts(panel, bt, TRAIN_ALL, ctx.cfg["stage1"], m4["init_months"], m4["step_months"], log,
                                    cache=common_dir / "mu_walk_forward.pkl")
    mu_oos = {t: v for t, v in mu_oos.items() if t in bt.sigmas}
    source = m4.get("forecast_source", "walk_forward")
    if source == "in_sample":      # ablation: the final Stage 1 (fitted on all training months) on the same months
        x_cols0, z_cols0 = feature_columns(panel)
        md0, _ = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols0, z_cols0)
        m1 = Ensemble([MLP(common["n_in"]) for _ in ctx.cfg["stage1"]["seeds"]])
        m1.load_state_dict(torch.load(common_dir / "stage1_ensemble.pt"))
        mu_oos = {t: v for t, v in mu_dict(m1, md0, sorted(mu_oos)).items()}
    elif source != "walk_forward":
        raise ValueError(f"unknown forecast_source {source}")
    ablation = dict(forecast_source=source, freeze=list(m4.get("freeze", [])), myopic=bool(m4.get("myopic", False)),
                    start_kappa=m4.get("start_kappa"), penalty=m4.get("penalty", "euler"))

    groups = sorted({calib_group(g) for t in TRAIN for g in bt.layer(t).inp.groups})
    gidx = {g: i for i, g in enumerate(groups)}
    fm = sorted(set(TRAIN) | set(VALID) | {t for t in forecast_months if t in bt.sigmas})
    feats = {t: month_features(bt, t, list(bt.sigmas[t][0]), gidx) for t in fm}

    log(f"{out.name}: objective {m4.get('objective', 'utility')}" + (f" (nu {m4.get('nu', 3.0)})" if m4.get("objective") == "student_t" else ""))
    log(f"{out.name}: forecasts {source}; ablation options {ablation}")
    log(f"{out.name}: meta-calibration on {len(mu_oos)} training months "
        f"({min(mu_oos)}..{max(mu_oos)}), {len(groups)} sector groups; config {conf}")
    t0 = time.time()
    cal, hist = learn_theta(bt, mu_oos, feats, groups, kappa, gamma, tp, lam_E=conf.get("lam_E", 0.0),
                            ridge=conf.get("ridge", m4["ridge"]), iters=m4["iters"], lr=m4["lr"], burn=m4["burn"],
                            b_prior=ctx.b_prior(), objective=m4.get("objective", "utility"), nu=float(m4.get("nu", 3.0)), log=log,
                            freeze=ablation["freeze"], myopic=ablation["myopic"], start_kappa=ablation["start_kappa"],
                            penalty=ablation["penalty"])
    hist.to_csv(out / "epochs.csv", index=False)
    (out / "theta.json").write_text(json.dumps(cal.as_dict(groups), indent=1))

    # validation exactly as for the two-stage scale: training path from equal weights, carried into validation
    x_cols, z_cols = feature_columns(panel)
    md, _ = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols, z_cols)
    model1 = Ensemble([MLP(common["n_in"]) for _ in ctx.cfg["stage1"]["seeds"]])
    model1.load_state_dict(torch.load(common_dir / "stage1_ensemble.pt"))
    mu1 = mu_dict(model1, md, fm)
    muc = apply_numpy(cal, mu1, feats)
    pt, W = bt.run({t: muc[t] for t in TRAIN}, gamma, TRAIN, keep_weights=True, start=ew_start(md, TRAIN[0]))
    pv, _ = bt.run({t: muc[t] for t in VALID}, gamma, VALID, start=carry(W, TRAIN[-1]))
    pv.to_csv(out / "validation_path.csv")
    v = path_stats(pv, gamma)
    gain = v["utility"] - common["two_stage_val_utility_tuned"]
    pickle.dump({str(t): muc[t] for t in sorted(set(VALID) | {t for t in forecast_months if t in bt.sigmas})},
                open(out / "mu.pkl", "wb"))
    summary = dict(config=conf, ablation=ablation, seed=seed, method="meta", criterion=v["utility"], best_epoch=int(gain > 0),
                   validation=v, two_stage_val_utility_tuned=common["two_stage_val_utility_tuned"], val_gain=gain,
                   n_oos_months=len(mu_oos), theta=cal.as_dict(groups), minutes=(time.time() - t0) / 60,
                   scale_start=float(kappa), scale_final=float(torch.exp(cal.s0)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"finished: validation utility {v['utility']:.5f} vs tuned two-stage {common['two_stage_val_utility_tuned']:.5f} "
        f"(gain {gain:+.5f}); Sharpe {v['sharpe']:.2f}")
    return 0
