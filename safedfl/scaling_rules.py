"""Alternative rules for scaling the Stage 1 forecasts (compared with Step 2 of SAFE-DFL), and diagnostics.
Nothing here changes the main results.

E. 'robust-fair' (array, one task per refit year), then 'fair-eval':
   grid_kappa_level : the two-stage scale kappa AND the level shift a chosen by grid search on the SAME
                      walk-forward out-of-sample training months, from the same equal-weighted start, with the
                      SAME robust (Student-t) utility as EI-DFL -- but no gradients, no group terms, no penalties.
                      This gives the benchmark the same information as EI-DFL.
   grid_kappa_only  : the same grid with a = 0 (only kappa, but chosen on the long walk-forward window).
   ic_scale         : Grinold-Kahn scaling  mu_i = mbar + IC * sigma_i * z_i,  where IC is the mean monthly rank IC of
                      the walk-forward forecasts on the training months, sigma_i the stock's monthly volatility from
                      Sigma_t and z_i the cross-sectional z-score of the Stage 1 forecast. No search at all.
   topn_buffer      : cost-aware rule without an optimiser: equal weights in the top N stocks by Stage 1 forecast;
                      a stock already held is kept while it ranks in the top B (turnover buffer). Same trading costs,
                      liquidity caps and sector caps (by count) as the optimised strategies. N and B fixed in advance.
F. Diagnostics (inside 'fair-eval'): CAPM and four-factor (IIMA) alphas, gross returns, holdings, cash and 36-month
   rolling market betas of every strategy; stock-level attribution of the months in ATTR_MONTHS.
"""
from __future__ import annotations

import json
import pickle
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .backtest import DUST
from .costs import trade_cost
from .data import period_months
from .evaluate import nw_lrv, perf
from .losses import robust_utility, utility
from .robust import _ic, load_mu, run_path, setup, summarise
from .schedule import require_frozen

KAPPAS = [float(2 ** (k / 2)) for k in range(15)]          # 1, 1.41, 2, ..., 128 (finer than the two-stage grid)
LEVELS = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]           # a; level shift 0.01 a per month (learned a: -0.12 .. 0.19)
TOPN, BUFFER = 50, 100
ATTR_MONTHS = ["2014-03", "2014-04"]                       # return months to explain stock by stock
FAIR = ["grid_kappa_level", "grid_kappa_only", "ic_scale"]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def calib(m: np.ndarray, kappa: float, a: float) -> np.ndarray:
    """Same map as EI-DFL with all group terms at zero: mbar + 0.01 a + kappa (m - mbar)."""
    c = m.mean()
    return c + 0.01 * a + kappa * (m - c)


def ic_scaled(m: np.ndarray, sigma: np.ndarray, ic: float) -> np.ndarray:
    """Grinold-Kahn: mbar + IC * sigma_i * z_i (no signal if the training IC is not positive)."""
    c, sd = m.mean(), m.std()
    if sd <= 0 or not np.isfinite(ic) or ic <= 0:
        return np.full_like(m, c)
    return c + ic * sigma * (m - c) / sd


def fair_jobs(ctx):
    return list(ctx.cfg["refit_years"])


def fair_dir(ctx, y):
    return ctx.res / "robustness" / "fair" / str(y)


def fair_unfinished(ctx):
    return [i for i, y in enumerate(fair_jobs(ctx)) if not (fair_dir(ctx, y) / "done.json").exists()]


def walk_forward_months(ctx, design, bt, cdir):
    """The walk-forward out-of-sample forecasts EI-DFL learned from (same months, same values)."""
    raw = pickle.load(open(cdir / "mu_walk_forward.pkl", "rb"))
    train = set(period_months(design, "train"))
    return {pd.Period(k, "M"): v for k, v in raw.items() if pd.Period(k, "M") in bt.sigmas and pd.Period(k, "M") in train}


# ------------------------------------------------------------------------------ E: one refit
def step_robust_fair(ctx, task: int):
    from .pipeline import _refit_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    y = fair_jobs(ctx)[task]
    out = fair_dir(ctx, y)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        _log(f"fair benchmarks, refit {y}: already finished")
        return 0
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, y)
    cdir = ctx.res / "refits" / str(y) / "common"
    common = json.loads((cdir / "common.json").read_text())
    gamma, kappa = common["gamma"], common["kappa"]
    m4 = ctx.cfg["meta"]
    burn, nu = int(m4["burn"]), float(m4.get("nu", 3.0))
    mu_oos = walk_forward_months(ctx, design, bt, cdir)
    months = sorted(mu_oos)
    ei_sum = json.loads((ctx.res / "refits" / str(y) / "ei_dfl_seed0" / "summary.json").read_text())
    _log(f"fair benchmarks, refit {y}: {len(months)} walk-forward months ({months[0]}..{months[-1]}); "
         f"EI-DFL learned on {ei_sum.get('n_oos_months')}; gamma {gamma:.3f}, two-stage kappa {kappa}")
    s0 = bt.sigmas[months[0]][0]
    start = dict(w=pd.Series(1.0 / len(s0), index=s0), w0=0.0, prev_t=None)

    # grid search (checkpointed: an interrupted job continues)
    gf = out / "grid.csv"
    rows = pd.read_csv(gf).to_dict("records") if gf.exists() else []
    done = {(round(r["kappa"], 6), round(r["a"], 6)) for r in rows}
    for k in KAPPAS:
        for a in LEVELS:
            if (round(k, 6), round(a, 6)) in done:
                continue
            t0 = time.time()
            p, _ = bt.run({t: calib(mu_oos[t], k, a) for t in months}, gamma, months, start=start)
            r = np.array(p["r_net"].values[burn:], dtype=float)
            rt = torch.as_tensor(r, dtype=torch.float64)
            rows.append(dict(kappa=k, a=a, robust_utility=float(robust_utility(rt, gamma, nu)), utility=float(utility(rt, gamma)),
                             sharpe=float(np.sqrt(12) * r.mean() / r.std()), mean_ann=float(12 * r.mean()),
                             vol_ann=float(np.sqrt(12) * r.std()), turnover=float(p["turnover"].values[burn:].mean()),
                             seconds=time.time() - t0))
            pd.DataFrame(rows).to_csv(gf, index=False)
        _log(f"  kappa {k:.2f} done")
    g = pd.DataFrame(rows)
    best = g.loc[g["robust_utility"].idxmax()]
    best0 = g[g["a"].abs() < 1e-12].loc[lambda d: d["robust_utility"].idxmax()]

    # Grinold-Kahn IC on the same walk-forward months
    ics = [_ic(mu_oos[t], bt.P[t].loc[list(bt.sigmas[t][0]), "exret_next"].values.astype(float)) for t in months]
    ic_bar = float(np.nanmean(ics))

    mu_s1 = pickle.load(open(cdir / "mu_stage1.pkl", "rb"))
    out_mu = {"grid_kappa_level": {}, "grid_kappa_only": {}, "ic_scale": {}}
    implied = []
    for key, m in mu_s1.items():
        t = pd.Period(key, "M")
        out_mu["grid_kappa_level"][key] = calib(m, float(best["kappa"]), float(best["a"]))
        out_mu["grid_kappa_only"][key] = calib(m, float(best0["kappa"]), 0.0)
        if t in bt.sigmas:
            sig = np.sqrt(np.clip(np.diag(bt.sigmas[t][1]), 0, None))
            out_mu["ic_scale"][key] = ic_scaled(m, sig, ic_bar)
            if m.std() > 0 and ic_bar > 0:
                implied.append(float(np.median(ic_bar * sig / m.std())))
    for v, mu in out_mu.items():
        (out / v).mkdir(exist_ok=True)
        pickle.dump(mu, open(out / v / "mu.pkl", "wb"))
    th = ei_sum.get("theta", {})
    choice = dict(refit=y, n_walk_forward_months=len(months), two_stage_kappa_validation=kappa,
                  grid_kappa_level_kappa=float(best["kappa"]), grid_kappa_level_a=float(best["a"]),
                  grid_kappa_level_robust_utility=float(best["robust_utility"]),
                  grid_kappa_only_kappa=float(best0["kappa"]), grid_kappa_only_robust_utility=float(best0["robust_utility"]),
                  ei_dfl_scale=th.get("scale"), ei_dfl_a=th.get("a"),
                  ic_walk_forward=ic_bar, ic_scale_implied_kappa_median=float(np.median(implied)) if implied else None,
                  grid_at_edge=bool(best["kappa"] in (KAPPAS[0], KAPPAS[-1]) or best["a"] in (LEVELS[0], LEVELS[-1])))
    (out / "choice.json").write_text(json.dumps(choice, indent=1))
    (out / "done.json").write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M"))))
    _log(f"refit {y}: grid kappa {best['kappa']:.2f}, a {best['a']:+.2f} (EI-DFL scale {th.get('scale', float('nan')):.2f}, "
         f"a {th.get('a', float('nan')):+.3f}); kappa-only {best0['kappa']:.2f}; walk-forward IC {ic_bar:.3f} "
         f"(implied kappa {choice['ic_scale_implied_kappa_median']})")
    return 0


# ------------------------------------------------------------------------------ cost-aware heuristic
def water_fill(u: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Equal weights summing to `total`, each capped at u_i; what the caps cannot absorb stays in cash."""
    n = len(u)
    w = np.zeros(n)
    free = np.ones(n, dtype=bool)
    left = total
    for _ in range(n + 1):
        if not free.any() or left <= 1e-15:
            break
        lvl = left / free.sum()
        capped = free & (u <= w + lvl + 1e-15)
        if not capped.any():
            w[free] += lvl
            break
        add = np.clip(u[capped] - w[capped], 0, None)
        w[capped] += add
        left -= add.sum()
        free &= ~capped
    return w


def topn_path(bt, mu_by_year, owner, warm, test, N: int = TOPN, B: int = BUFFER) -> pd.DataFrame:
    """Top-N with a turnover buffer, same accounting as Backtest.run (drift, exits at cost, costs, net excess return)."""
    months = list(warm) + list(test)
    s = bt.sigmas[months[0]][0]
    w_prev, w0_prev, prev_t = pd.Series(dtype=float), 0.0, None
    rows = []
    for j, t in enumerate(months):
        sids = list(bt.sigmas[t][0])
        if prev_t is not None and len(w_prev):
            Rprev = bt.P[prev_t].loc[w_prev.index, "ret_next"].fillna(0.0)
            rf = float(bt.P[prev_t]["rf_next"].iloc[0])
            gross = w0_prev * rf + float((w_prev * Rprev).sum())
            wplus_all = w_prev * (1 + Rprev) / (1 + gross)
        elif j == 0:
            wplus_all = pd.Series(1.0 / len(s), index=s)
        else:
            wplus_all = pd.Series(dtype=float)
        wplus = wplus_all.reindex(sids).fillna(0.0).values
        exits = wplus_all[~wplus_all.index.isin(sids)]
        exit_cost = 0.0
        if len(exits):
            ce, ke = bt.coefficients(list(exits.index), t)
            exit_cost = trade_cost(exits.values, ce, ke)
        inp = bt.layer(t).inp
        m = np.asarray(mu_by_year[owner[t]][str(t)], dtype=float)
        rank = pd.Series(m, index=sids).rank(ascending=False, method="first")
        groups = pd.Series([str(x) for x in inp.groups], index=sids)
        held = [x for x, v in zip(sids, wplus) if v > DUST and j > 0]
        sel = sorted([x for x in held if rank[x] <= B], key=lambda x: rank[x])[:N]
        cap_n = max(1, int(np.floor(inp.sbar * N + 1e-9)))
        cnt = groups[sel].value_counts().to_dict() if sel else {}
        for x in rank.sort_values().index:
            if len(sel) >= N:
                break
            if x in sel:
                continue
            gname = groups[x]
            if not gname.startswith("U:") and cnt.get(gname, 0) >= cap_n:
                continue
            sel.append(x)
            cnt[gname] = cnt.get(gname, 0) + 1
        pos = {x: i for i, x in enumerate(sids)}
        idx = np.array([pos[x] for x in sel], dtype=int)
        w = np.zeros(len(sids))
        w[idx] = water_fill(np.asarray(inp.u, dtype=float)[idx], 1.0)
        w0 = 1.0 - w.sum()
        rowsP = bt.P[t].loc[sids]
        ex = rowsP["exret_next"].values
        ex = np.where(np.isfinite(ex), ex, -rowsP["rf_next"].values)
        tc = trade_cost(w - wplus, inp.c_lin, inp.k_imp)
        gross_ex = float(w @ ex)
        rows.append(dict(month=t, r_net=gross_ex - tc - exit_cost, r_gross=gross_ex, cost=tc + exit_cost,
                         turnover=float(np.abs(w - wplus).sum() + exits.abs().sum()), n_hold=int((w > 1e-6).sum()), cash=w0))
        w_prev = pd.Series(w, index=sids)[w > DUST]
        w0_prev, prev_t = w0, t
    p = pd.DataFrame(rows).set_index("month").loc[list(test)]
    p.index = p.index + 1
    return p


# ------------------------------------------------------------------------------ F: diagnostics
def load_ff4(ctx) -> pd.DataFrame | None:
    f = ctx.macro / "iima_ff4_monthly.csv"
    if not f.exists():
        return None
    ff = pd.read_csv(f)
    cols = {c.strip().upper(): c for c in ff.columns}
    date = cols.get("DATE") or cols.get("MONTH") or ff.columns[0]
    ff.index = pd.PeriodIndex(ff[date].astype(str).str[:7], freq="M")
    out = pd.DataFrame(index=ff.index)
    for k in ("MF", "SMB", "HML", "WML"):
        if k not in cols:
            return None
        out[k] = pd.to_numeric(ff[cols[k]], errors="coerce") / 100
    return out


def ols_nw(y: pd.Series, X: pd.DataFrame) -> dict:
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    Y = df["y"].values
    Z = np.column_stack([np.ones(len(df)), df[X.columns].values])
    T = len(Y)
    ZtZ = Z.T @ Z / T
    b = np.linalg.solve(ZtZ, Z.T @ Y / T)
    u = Y - Z @ b
    V = np.linalg.inv(ZtZ) @ nw_lrv(Z * u[:, None]) @ np.linalg.inv(ZtZ) / T
    se = np.sqrt(np.diag(V))
    r2 = 1 - u.var() / Y.var()
    d = dict(alpha_ann=12 * b[0], alpha_t=b[0] / se[0], r2=r2, months=T)
    for i, c in enumerate(X.columns):
        d[f"b_{c}"], d[f"t_{c}"] = b[i + 1], b[i + 1] / se[i + 1]
    return d


def diagnostics(ctx, R: pd.DataFrame, paths: dict, out) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ff = load_ff4(ctx)
    rows = []
    for n in R:
        d = dict(strategy=n)
        if ff is not None:
            d.update({f"capm_{k}": v for k, v in ols_nw(R[n], ff[["MF"]]).items()})
            d.update({f"ff4_{k}": v for k, v in ols_nw(R[n], ff[["MF", "SMB", "HML", "WML"]]).items()})
        if "market_ew" in R and n != "market_ew":
            d.update({f"vs_ew_{k}": v for k, v in ols_nw(R[n], R[["market_ew"]]).items()})
        p = paths.get(n)
        if p is not None:
            p = p.loc[[t for t in R.index if t in p.index]]
            rg = p["r_gross"]
            d.update(net_mean_ann=12 * p["r_net"].mean(), gross_mean_ann=12 * rg.mean(),
                     gross_sharpe=float(np.sqrt(12) * rg.mean() / rg.std()), cost_bp=1e4 * p["cost"].mean(),
                     turnover=p["turnover"].mean(), holdings_median=float(p["n_hold"].median()),
                     holdings_min=float(p["n_hold"].min()), cash_mean=float(p["cash"].mean()) if "cash" in p else np.nan,
                     cash_max=float(p["cash"].max()) if "cash" in p else np.nan)
        rows.append(d)
    pd.DataFrame(rows).to_csv(out / "alphas_and_portfolio_stats.csv", index=False)
    if ff is not None:
        mf = ff["MF"]
        roll = {}
        for n in R:
            df = pd.concat([R[n], mf], axis=1).dropna()
            cov = df.iloc[:, 0].rolling(36).cov(df.iloc[:, 1])
            roll[n] = cov / df.iloc[:, 1].rolling(36).var()
        pd.DataFrame(roll).to_csv(out / "rolling_beta_36m.csv")
        ann = pd.DataFrame(roll)
        ann.groupby(ann.index.year).mean().to_csv(out / "beta_by_year.csv")
    else:
        _log("IIMA four-factor file not found or without MF/SMB/HML/WML: factor alphas skipped")


def attribution(ctx, bt, mus: dict, owner, gamma, warm, test, out, months=ATTR_MONTHS, top: int = 15) -> None:
    """Weights x next-month returns, stock by stock, for the given return months (label = month earned)."""
    out.mkdir(parents=True, exist_ok=True)
    s = bt.sigmas[warm[0]][0]
    W = {}
    for name, mu_by_year in mus.items():
        mu = {t: mu_by_year[owner[t]][str(t)] for t in warm + test}
        _, W[name] = bt.run(mu, gamma, warm + test, keep_weights=True, start=dict(w=pd.Series(1.0 / len(s), index=s), w0=0.0, prev_t=None))
    keepcols = [c for c in ("symbol", "isin", "cap_group", "sector", "ret_next", "exret_next", "rf_next", "tv_3m", "rev", "mom12", "exit_type")]
    rows, big = [], []
    for lab in months:
        t = pd.Period(lab, "M") - 1                 # formation month
        if t not in bt.P:
            continue
        P = bt.P[t]
        sids = list(bt.sigmas[t][0])
        for name in W:
            if t not in W[name]:
                continue
            w = W[name][t]["w"]
            ex = P.loc[w.index, "exret_next"].astype(float)
            c = (w * ex).dropna()
            for sid in c.abs().sort_values(ascending=False).index[:top]:
                r = dict(return_month=lab, strategy=name, sid=sid, weight=float(w[sid]), contribution=float(c[sid]),
                         share_of_month=float(c[sid] / c.sum()) if c.sum() != 0 else np.nan, month_total=float(c.sum()))
                r.update({k: P.at[sid, k] for k in keepcols if k in P.columns})
                rows.append(r)
        ret = P.loc[sids, "ret_next"].astype(float)
        for sid in ret[ret.abs() > 0.4].index:      # extreme moves among all portfolio-universe stocks (EW channel)
            r = dict(return_month=lab, sid=sid, ret_next=float(ret[sid]),
                     **{f"w_{n}": float(W[n][t]["w"].get(sid, 0.0)) for n in W if t in W[n]})
            r.update({k: P.at[sid, k] for k in keepcols if k in P.columns and k != "ret_next"})
            big.append(r)
    pd.DataFrame(rows).to_csv(out / "attribution_top_contributors.csv", index=False)
    pd.DataFrame(big).to_csv(out / "attribution_extreme_moves.csv", index=False)


# ------------------------------------------------------------------------------ E + F evaluation
def step_fair_eval(ctx):
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = fair_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} fair-benchmark refits are not finished: tasks {todo}")
        return 2
    rob = ctx.res / "robustness"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    g_build = {t: gamma[t] for t in warm + test}
    bs = ctx.cfg["bootstrap"]
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    paths = {}
    for v in FAIR:
        paths[v] = run_path(bt, {y: pickle.load(open(fair_dir(ctx, y) / v / "mu.pkl", "rb")) for y in years}, owner, g_build, warm, test)
        _log(f"{v}: test path done")
    s1 = {y: load_mu(ctx.res / "refits" / str(y) / "common", None, "pto", 1) for y in years}
    paths["topn_buffer"] = topn_path(bt, s1, owner, warm, test)
    _log("topn_buffer: test path done")
    for n in ("ei_dfl", "dfl_no_pricing", "s_pto", "pto"):
        f = ctx.res / "evaluation" / f"path_{n}.csv"
        if f.exists():
            p = pd.read_csv(f, index_col=0)
            p.index = pd.PeriodIndex(p.index.astype(str), freq="M")
            paths[n] = p
    new = FAIR + ["topn_buffer"]
    R = pd.DataFrame({v: paths[v]["r_net"] for v in new})
    for n in ("ei_dfl", "s_pto", "pto", "dfl_no_pricing", "market_ew", "market_tvw"):
        R[n] = main[n]
    R.to_csv(rob / "fair_returns.csv")
    tab = summarise(R[new + ["ei_dfl", "pto", "s_pto", "market_ew"]], paths, g_ret, bs)
    vs_ei = {v: summarise(R[[v, "ei_dfl"]], paths, g_ret, bs, ref="ei_dfl").set_index("strategy").loc[v] for v in new}
    for k in ("mean_diff_ann", "mean_diff_t_nw", "sharpe_diff", "sharpe_diff_p_boot"):
        tab[f"vs_ei_dfl_{k}"] = tab["strategy"].map(lambda n: vs_ei[n][f"vs_ei_dfl_{k}"] if n in vs_ei else np.nan)
    tab.to_csv(rob / "fair_summary.csv", index=False)
    ch = pd.DataFrame([json.loads((fair_dir(ctx, y) / "choice.json").read_text()) for y in years])
    ch.to_csv(rob / "fair_choices.csv", index=False)
    for _, r in tab.iterrows():
        _log(f"{r['strategy']}: Sharpe {r['sharpe']:.3f}")
    diag = rob / "diagnostics"
    diagnostics(ctx, R, paths, diag)
    mus = {n: {y: load_mu(ctx.res / "refits" / str(y) / "common", ctx.res / "refits" / str(y) / f"{n}_seed0", n,
                          commons[y]["kappa"]) for y in years} for n in ("ei_dfl", "s_pto")}
    attribution(ctx, bt, mus, owner, g_build, warm, test, diag)
    z = rob.parent / "fair_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in [rob / "fair_summary.csv", rob / "fair_returns.csv", rob / "fair_choices.csv", *sorted(diag.glob("*.csv"))]:
            f.write(p, p.relative_to(rob.parent))
        for y in years:
            for name in ("grid.csv", "choice.json"):
                p = fair_dir(ctx, y) / name
                if p.exists():
                    f.write(p, p.relative_to(rob.parent))
    _log(f"fair benchmarks and diagnostics finished; {z} written")
    return 0
