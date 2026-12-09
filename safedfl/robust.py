"""Robustness analyses of the main run, and the sensitivity and ablation runs of the EI-DFL benchmark.
Nothing here changes the main results.

A. Trading frictions and capacity ('robust-frictions'): the frozen forecasts of every strategy are
   re-run through the portfolio problem with different costs, fund sizes and limits. No model is
   retrained; only the portfolio construction and the cost accounting change.
B. Forecast accuracy ('robust-frictions' too): monthly rank information coefficients of the Stage 1
   and EI-DFL forecasts in the test period, next to in-sample and validation accuracy.
C. Parameter sensitivity ('robust-params', array; then 'robust-eval'): the calibration is re-learned
   in every refit with one setting changed at a time (nu, lambda_E, ridge, mu0). Stage 1 and its
   walk-forward forecasts are reused unchanged. These runs are labelled post-hoc: they show how
   sensitive the result is, and are never used to choose a specification.
"""
from __future__ import annotations

import copy
import json
import pickle
import shutil
import time

import numpy as np
import pandas as pd

from . import testports
from .backtest import Backtest
from .costs import CRORE, c_stat, load_schedule
from .data import period_months
from .evaluate import compare, nw_lrv, perf
from .schedule import refit_design, require_frozen, test_months

SCENARIOS = {
    "base": {},
    "costs_x0.5": {"cost_mult": 0.5},
    "costs_x2": {"cost_mult": 2.0},
    "brokerage_2bp": {"brokerage": 0.0002},
    "brokerage_10bp": {"brokerage": 0.0010},
    "aum_fixed_1000cr": {"aum_fixed": 1000 * CRORE},
    "aum_scaled_5000cr": {"aum_mult": 5.0},
    "rho_5pct": {"rho": 0.05},
    "rho_20pct": {"rho": 0.20},
    "no_sector_caps": {"sbar": 1.0},
}

VARIANTS = {
    "nu_2": {"nu": 2.0},
    "nu_5": {"nu": 5.0},
    "plain_utility": {"objective": "utility"},
    "lamE_0.1": {"lam_E": 0.1},
    "lamE_1": {"lam_E": 1.0},
    "ridge_0.03": {"ridge": 0.03},
    "ridge_0.3": {"ridge": 0.3},
    "mu0_0.003": {"mu0": 0.003},
    "mu0_0.008": {"mu0": 0.008},
}

# D. Ablations ('robust-ablation', array; then 'ablation-eval'): one part of the proposed method is removed or
#    changed at a time; everything else (Stage 1, walk-forward forecasts, gamma, kappa*, settings) is the main run's.
ABLATIONS = {
    "in_sample_forecasts": {"forecast_source": "in_sample"},   # learn theta on in-sample Stage 1 forecasts (same months)
    "scale_only": {"freeze": ["s_liq", "s_grp"]},              # learn only the overall scale s0 and the level a
    "no_sector_terms": {"freeze": ["s_grp"]},
    "no_liquidity_terms": {"freeze": ["s_liq"]},
    "myopic_gradient": {"myopic": True},                       # no gradient through the carried weights
    "no_ridge": {"ridge": 0.0},
    "start_kappa_1": {"start_kappa": 1.0},                     # start (and ridge centre) at the raw forecasts
    # controls for the Euler penalty: same weight lam_E and normalisation, but a plain penalty instead
    "variance_penalty": {"penalty": "variance"},               # variance of the net return path
    "turnover_penalty": {"penalty": "turnover"},               # mean monthly turnover of the path
}
META_KEYS = ("nu", "objective", "forecast_source", "freeze", "myopic", "start_kappa", "penalty")

STRATS = ["ei_dfl", "dfl_no_pricing", "s_pto", "pto"]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ shared pieces
def setup(ctx, bt):
    years = ctx.cfg["refit_years"]
    designs = {y: refit_design(ctx.design, y, ctx.cfg["last_target"]) for y in years}
    commons = {y: json.loads((ctx.res / "refits" / str(y) / "common" / "common.json").read_text()) for y in years}
    warm = [t for t in period_months(designs[years[0]], "valid") if t in bt.sigmas]
    test = [t for y in years for t in test_months(designs[y]) if t in bt.sigmas]
    owner = {t: years[0] for t in warm} | {t: y for y in years for t in test_months(designs[y])}
    gamma = {t: commons[owner[t]]["gamma"] for t in warm + test}
    return years, designs, commons, warm, test, owner, gamma


def load_mu(common_dir, model_dir, name, kappa):
    """Forecast dict (str(month) -> array over P_t) of one strategy for one refit."""
    if name in ("s_pto", "pto"):
        mu = pickle.load(open(common_dir / "mu_stage1.pkl", "rb"))
        k = kappa if name == "s_pto" else 1
        return {k_: v.mean() + k * (v - v.mean()) for k_, v in mu.items()}
    return pickle.load(open(model_dir / "mu.pkl", "rb"))


def run_path(bt, mu_by_year, owner, gamma, warm, test):
    mu = {t: mu_by_year[owner[t]][str(t)] for t in warm + test}
    s = bt.sigmas[warm[0]][0]
    p, _ = bt.run(mu, gamma, warm + test, start=dict(w=pd.Series(1.0 / len(s), index=s), w0=0.0, prev_t=None))
    p = p.loc[test]
    p.index = p.index + 1
    return p


def alpha_nw(y: pd.Series, x: pd.Series) -> dict:
    df = pd.concat([y, x], axis=1).dropna()
    Y, X = df.iloc[:, 0].values, np.column_stack([np.ones(len(df)), df.iloc[:, 1].values])
    T = len(Y)
    XtX = X.T @ X / T
    b = np.linalg.solve(XtX, X.T @ Y / T)
    u = Y - X @ b
    S = nw_lrv(X * u[:, None])
    V = np.linalg.inv(XtX) @ S @ np.linalg.inv(XtX) / T
    se = np.sqrt(np.diag(V))
    return dict(alpha_ann=12 * b[0], alpha_t=b[0] / se[0], beta=b[1])


def summarise(R: pd.DataFrame, paths: dict, g_ret: pd.Series, bs: dict, ref: str = "s_pto") -> pd.DataFrame:
    rows = []
    gbar = float(g_ret.mean())
    for n in R:
        r = dict(strategy=n, **perf(R[n], g_ret, paths[n]["turnover"] if n in paths else None,
                                    paths[n]["cost"] if n in paths else None))
        if n not in (ref, "market_ew", "market_tvw") and ref in R:
            c = compare(R[n], R[ref], gbar, bs["draws"], bs["mean_block"])
            r.update({f"vs_{ref}_{k}": c[k] for k in ("mean_diff_ann", "mean_diff_t_nw", "ce_diff_m", "ce_diff_p_boot",
                                                       "sharpe_diff", "sharpe_diff_p_boot")})
        if n not in ("market_ew", "market_tvw") and "market_ew" in R:
            r.update({f"vs_ew_{k}": v for k, v in alpha_nw(R[n], R["market_ew"]).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def scenario_backtest(ctx, base: Backtest, panel_P, sc: dict) -> Backtest:
    cstat = base.cstat
    if "brokerage" in sc:
        sched = load_schedule(ctx.ref / "cost_schedule.csv")
        cstat = pd.Series({m: c_stat(sched, m.to_timestamp(how="end"), brokerage=sc["brokerage"]) for m in base.cstat.index})
    aum = base.aum
    if "aum_fixed" in sc:
        aum = pd.Series(float(sc["aum_fixed"]), index=base.aum.index)
    if "aum_mult" in sc:
        aum = base.aum * float(sc["aum_mult"])
    par = dict(base.par)
    bt = Backtest(panel_P, base.sigmas, base.costs.reset_index(), cstat, aum, ubar=par["ubar"], rho=sc.get("rho", par["rho"]),
                  sbar=sc.get("sbar", par["sbar"]), wbar0=par["wbar0"], kappa=par["kappa"], Y=par["Y"], cap_col=base.cap_col)
    bt.par["cost_mult"] = float(sc.get("cost_mult", 1.0))
    return bt


# ------------------------------------------------------------------------------ A + B
def step_robust_frictions(ctx):
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    out = ctx.res / "robustness" / "frictions"
    out.mkdir(parents=True, exist_ok=True)
    panel, panel_P, bt0, tp0 = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt0)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    mus = {n: {y: load_mu(ctx.res / "refits" / str(y) / "common", ctx.res / "refits" / str(y) / f"{n}_seed0", n,
                          commons[y]["kappa"]) for y in years} for n in STRATS}
    bs = ctx.cfg["bootstrap"]
    allrows = []
    for name, sc in SCENARIOS.items():
        f = out / f"{name}.csv"
        if f.exists():
            allrows.append(pd.read_csv(f))
            continue
        t0 = time.time()
        bt = scenario_backtest(ctx, bt0, panel_P, sc)
        paths = {n: run_path(bt, mus[n], owner, gamma, warm, test) for n in STRATS}
        net, _, _ = testports.build(panel_P, bt, warm + test)
        net = net.loc[[t for t in test if t in net.index]]
        net.index = net.index + 1
        R = pd.DataFrame({n: paths[n]["r_net"] for n in STRATS} | {"market_ew": net["ew"], "market_tvw": net["tvw"]})
        R.to_csv(out / f"returns_{name}.csv")
        tab = summarise(R, paths, g_ret, bs)
        tab.insert(0, "scenario", name)
        tab.to_csv(f, index=False)
        allrows.append(tab)
        _log(f"scenario {name} ({time.time() - t0:.0f}s): EI-DFL Sharpe {tab.set_index('strategy').loc['ei_dfl', 'sharpe']:.3f}, "
             f"tuned two-stage {tab.set_index('strategy').loc['s_pto', 'sharpe']:.3f}")
    pd.concat(allrows).to_csv(out / "summary.csv", index=False)
    forecast_accuracy(ctx, bt0, years, designs, commons)
    (out / "done.json").write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M"), scenarios=list(SCENARIOS))))
    _log("robustness A and B finished")
    return 0


def _ic(mu: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(mu)
    if ok.sum() < 10:
        return np.nan
    return float(pd.Series(mu[ok]).rank().corr(pd.Series(y[ok]).rank()))


def forecast_accuracy(ctx, bt, years, designs, commons):
    out = ctx.res / "robustness" / "forecast_accuracy"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for y in years:
        d = ctx.res / "refits" / str(y)
        s1 = pickle.load(open(d / "common" / "mu_stage1.pkl", "rb"))
        ei = pickle.load(open(d / "ei_dfl_seed0" / "mu.pkl", "rb"))
        for t in test_months(designs[y]):
            if t not in bt.sigmas or str(t) not in s1:
                continue
            ex = bt.P[t].loc[list(bt.sigmas[t][0]), "exret_next"].values.astype(float)
            rows.append(dict(refit=y, month=str(t + 1), ic_stage1=_ic(s1[str(t)], ex), ic_ei_dfl=_ic(ei[str(t)], ex)))
    m = pd.DataFrame(rows)
    m.to_csv(out / "monthly_ic.csv", index=False)

    def stats(x):
        x = x.dropna().values
        se = np.sqrt(nw_lrv(x[:, None])[0, 0] / len(x))
        return dict(mean_ic=x.mean(), nw_t=x.mean() / se, share_positive=(x > 0).mean(), months=len(x))
    summ = [dict(scope="test 2008-2025", forecast=c, **stats(m[c])) for c in ("ic_stage1", "ic_ei_dfl")]
    for y in years:
        g = m[m["refit"] == y]
        summ += [dict(scope=f"refit {y}", forecast=c, **stats(g[c])) for c in ("ic_stage1", "ic_ei_dfl")]
    pd.DataFrame(summ).to_csv(out / "ic_summary.csv", index=False)
    fit = []
    for y in years:
        f = pd.read_csv(ctx.res / "refits" / str(y) / "common" / "stage1_fit.csv", index_col=0)
        fit.append(dict(refit=y, train_rnc=f.loc["rnc", "train"], validation_rnc=f.loc["rnc", "validation"]))
    pd.DataFrame(fit).to_csv(out / "stage1_in_sample_vs_validation.csv", index=False)


# ------------------------------------------------------------------------------ C
def param_jobs(ctx):
    return [(v, y) for v in VARIANTS for y in ctx.cfg["refit_years"]]


def variant_ctx(ctx, v, table=None):
    ov = (table or VARIANTS)[v]
    c2 = copy.copy(ctx)
    c2.cfg = copy.deepcopy(ctx.cfg)
    for k in META_KEYS:
        if k in ov:
            c2.cfg["meta"][k] = ov[k]
    if "mu0" in ov:
        c2.cfg["stage2"]["b_prior"] = [ov["mu0"], c2.cfg["stage2"]["b_prior"][1]]
    return c2


def step_robust_params(ctx, task: int):
    from .ei_dfl import run_meta
    from .pipeline import _refit_inputs, run_common
    v, y = param_jobs(ctx)[task]
    ov = VARIANTS[v]
    c2 = variant_ctx(ctx, v)
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, y)
    out = ctx.res / "robustness" / "params" / v / str(y)
    main_common = ctx.res / "refits" / str(y) / "common"
    if "mu0" in ov:          # gamma, kappa and b depend on mu0: recompute them, reusing the frozen Stage 1
        common_dir = out / "common"
        common_dir.mkdir(parents=True, exist_ok=True)
        for f in ("stage1_ensemble.pt", "mu_walk_forward.pkl"):
            if not (common_dir / f).exists():
                shutil.copy(main_common / f, common_dir / f)
        run_common(c2, design, panel, panel_P, bt, tp, common_dir, forecast_months=test_months(design))
    else:
        common_dir = main_common
    conf = {k: val for k, val in rec["ei_dfl"].items() if k != "name"}
    for k in ("lam_E", "ridge"):
        if k in ov:
            conf[k] = ov[k]
    _log(f"robustness variant {v}, refit {y}: {ov}")
    return run_meta(c2, design, panel, bt, tp, common_dir, out / "ei_dfl_seed0", conf, 0,
                    forecast_months=test_months(design), log=_log)


def params_unfinished(ctx):
    return [i for i, (v, y) in enumerate(param_jobs(ctx))
            if not (ctx.res / "robustness" / "params" / v / str(y) / "ei_dfl_seed0" / "summary.json").exists()]


def step_robust_eval(ctx):
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    if not (ctx.res / "robustness" / "frictions" / "done.json").exists():
        _log("part A/B (robust-frictions) is not finished yet")
        return 2
    todo = params_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} parameter-sensitivity runs are not finished: {todo}")
        return 2
    out = ctx.res / "robustness"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    bs = ctx.cfg["bootstrap"]
    rows = []
    for v in VARIANTS:
        base = out / "params" / v
        own = (base / str(years[0]) / "common" / "common.json").exists()
        cdir = {y: (base / str(y) / "common") if own else (ctx.res / "refits" / str(y) / "common") for y in years}
        cm = {y: json.loads((cdir[y] / "common.json").read_text()) for y in years}
        g_build = {t: cm[owner[t]]["gamma"] for t in warm + test}
        paths = {"ei_dfl": run_path(bt, {y: load_mu(cdir[y], base / str(y) / "ei_dfl_seed0", "ei_dfl", cm[y]["kappa"]) for y in years},
                                    owner, g_build, warm, test)}
        R = pd.DataFrame({"ei_dfl": paths["ei_dfl"]["r_net"], "s_pto": main["s_pto"],
                          "market_ew": main["market_ew"]})
        if own:          # the two-stage benchmark under the same mu0
            paths["s_pto_variant"] = run_path(
                bt, {y: load_mu(cdir[y], None, "s_pto", cm[y]["kappa"]) for y in years}, owner, g_build, warm, test)
            R["s_pto_variant"] = paths["s_pto_variant"]["r_net"]
        R.to_csv(out / f"params_returns_{v}.csv")
        tab = summarise(R, paths, g_ret, bs)
        tab.insert(0, "variant", v)
        rows.append(tab)
        _log(f"variant {v}: EI-DFL Sharpe {tab.set_index('strategy').loc['ei_dfl', 'sharpe']:.3f}")
    ref = summarise(main[["ei_dfl", "s_pto", "market_ew"]], {}, g_ret, bs)
    ref.insert(0, "variant", "main (nu 3, lamE 0.3, ridge 0.1, mu0 0.005)")
    pd.concat([ref] + rows).to_csv(out / "params_summary.csv", index=False)
    shutil.make_archive(str(out.parent / "robustness_results"), "zip", out.parent, "robustness")
    _log("robustness C finished; output/robustness_results.zip written")
    return 0


# ------------------------------------------------------------------------------ D (ablations)
def ablation_jobs(ctx):
    return [(v, y) for v in ABLATIONS for y in ctx.cfg["refit_years"]]


def step_robust_ablation(ctx, task: int):
    from .ei_dfl import run_meta
    from .pipeline import _refit_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    v, y = ablation_jobs(ctx)[task]
    ov = ABLATIONS[v]
    c2 = variant_ctx(ctx, v, ABLATIONS)
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, y)
    out = ctx.res / "robustness" / "ablations" / v / str(y)
    common_dir = ctx.res / "refits" / str(y) / "common"
    conf = {k: val for k, val in rec["ei_dfl"].items() if k != "name"}
    for k in ("lam_E", "ridge"):
        if k in ov:
            conf[k] = ov[k]
    _log(f"ablation {v}, refit {y}: {ov}")
    return run_meta(c2, design, panel, bt, tp, common_dir, out / "ei_dfl_seed0", conf, 0,
                    forecast_months=test_months(design), log=_log)


def ablations_unfinished(ctx):
    return [i for i, (v, y) in enumerate(ablation_jobs(ctx))
            if not (ctx.res / "robustness" / "ablations" / v / str(y) / "ei_dfl_seed0" / "summary.json").exists()]


def step_ablation_eval(ctx):
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = ablations_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} ablation runs are not finished: {todo}")
        return 2
    out = ctx.res / "robustness"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    bs = ctx.cfg["bootstrap"]
    g_build = {t: gamma[t] for t in warm + test}
    rows = []
    for v in ABLATIONS:
        base = out / "ablations" / v
        cdir = {y: ctx.res / "refits" / str(y) / "common" for y in years}
        paths = {"ablation": run_path(bt, {y: load_mu(cdir[y], base / str(y) / "ei_dfl_seed0", "ei_dfl", commons[y]["kappa"])
                                           for y in years}, owner, g_build, warm, test)}
        R = pd.DataFrame({"ablation": paths["ablation"]["r_net"], "ei_dfl": main["ei_dfl"],
                          "s_pto": main["s_pto"], "market_ew": main["market_ew"]})
        R.to_csv(out / f"ablation_returns_{v}.csv")
        tab = summarise(R[["ablation", "s_pto", "market_ew"]], paths, g_ret, bs)
        vs_main = summarise(R[["ablation", "ei_dfl"]], paths, g_ret, bs, ref="ei_dfl").set_index("strategy").loc["ablation"]
        tab = tab[tab.strategy == "ablation"].copy()
        for k in ("mean_diff_ann", "mean_diff_t_nw", "sharpe_diff", "sharpe_diff_p_boot"):
            tab[f"vs_ei_dfl_{k}"] = vs_main[f"vs_ei_dfl_{k}"]
        sums = {y: json.loads((base / str(y) / "ei_dfl_seed0" / "summary.json").read_text()) for y in years}
        tab["val_gain_development"] = sums[years[0]]["val_gain"]          # the development (2007) validation check
        tab["refits_val_gain_positive"] = sum(sums[y]["val_gain"] > 0 for y in years)
        tab["mean_scale_ratio"] = float(np.mean([sums[y]["scale_final"] / sums[y]["scale_start"] for y in years]))
        tab.insert(0, "ablation", v)
        rows.append(tab)
        _log(f"ablation {v}: Sharpe {tab['sharpe'].iloc[0]:.3f} (EI-DFL 0.456), development validation gain "
             f"{tab['val_gain_development'].iloc[0]:+.5f}")
    pd.concat(rows).to_csv(out / "ablation_summary.csv", index=False)
    zip_ablations(out)
    _log("ablations finished; output/ablation_results.zip written")
    return 0


def zip_ablations(rob) -> str:
    """output/ablation_results.zip: summary, monthly returns and each run's summary, theta and learning curve."""
    import zipfile
    z = rob.parent / "ablation_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in [rob / "ablation_summary.csv", *sorted(rob.glob("ablation_returns_*.csv"))]:
            if p.exists():
                f.write(p, p.relative_to(rob.parent))
        for p in sorted((rob / "ablations").rglob("*")):
            if p.is_file() and p.name in ("summary.json", "theta.json", "epochs.csv", "validation_path.csv"):
                f.write(p, p.relative_to(rob.parent))
    return str(z)
