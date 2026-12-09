"""Step 3 of SAFE-DFL: end-to-end fine-tuning of the whole forecasting network through the portfolio problem.

Steps:
  'safedfl'               (job array, one task per variant x refit year)
  'safedfl-eval'          test-period paths, statistics, forecast accuracy and diagnostics
  'safedfl-frictions'     trading-friction and fund-size scenarios
  'safedfl-checks'        (job array) seeds, learning rates, loss settings and ablations of Step 3
  'safedfl-checks-eval'   summary of the checks

Variants:
  safe_dfl : the proposed method. Loss = - net utility of the portfolio path (normalised by U0)
             + w_F x forecast-fit term (-RNC over the training universe, normalised by F0); w_F is set by
             the ratio of gradient norms on the output layer (exponential smoothing, clipped to [0.1, 10]).
  d_e2e    : benchmark with the decision loss only (w_F = 0).

Both start from the Stage 1 ensemble of the main run, with the forecast scale starting at kappa* (Step 2)
and learned, use the same gamma, costs, limits and fund size, and stop early on the same 24 validation
months (best smoothed validation utility; epoch 0 = S-PTO). No Euler penalty and no robust reward.
Gradients are exact, through the sequence of portfolios (train.Stage2).
"""
from __future__ import annotations

import json
import pickle
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .data import period_months
from .robust import _ic, run_path, setup, summarise
from .schedule import require_frozen, test_months

SAFEDFL_VARIANTS = {
    "safe_dfl": {"lam_F": 1.0},
    "d_e2e": {"lam_F": 0.0},
}
SAFEDFL_SETTINGS = dict(trainable="all", lam_E=0.0, lam_S=0.0, wd=1e-4)
INCOMPLETE = 3

# I. Ablations, sensitivity and seed stability of the proposed method ('safedfl-checks', array, one task per
#    check x refit; then 'safedfl-checks-eval'). Each changes one thing in the proposed safe_dfl run.
SAFEDFL_CHECKS = {
    "chk_start_kappa1": {"init_scale": 1.0},          # ablation: no Step 2 (start at the raw forecasts)
    "chk_last_layer": {"trainable": "last"},          # ablation: train the output layers (and scale) only
    "chk_fixed_wF": {"gradnorm": False},              # ablation: fit weight fixed at 1, no gradient-norm balancing
    "chk_euler": {"lam_E": 0.3},                      # ablation: add the Euler (asset-pricing) penalty
    "chk_lr_1e-4": {"lr": 1e-4},                      # sensitivity: learning rate
    "chk_lr_1e-3": {"lr": 1e-3},
    "chk_seed1": {"seed": 1},                         # stability: other random seed (block sampling, dropout)
    "chk_seed2": {"seed": 2},
}


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safedfl_jobs(ctx):
    return [(v, y) for v in SAFEDFL_VARIANTS for y in ctx.cfg["refit_years"]]


def safedfl_dir(ctx, v, y):
    return ctx.res / "robustness" / "safe_dfl" / v / str(y)


def safedfl_unfinished(ctx):
    return [i for i, (v, y) in enumerate(safedfl_jobs(ctx)) if not (safedfl_dir(ctx, v, y) / "summary.json").exists()]


def check_jobs(ctx):
    return [(v, y) for v in SAFEDFL_CHECKS for y in ctx.cfg["refit_years"]]


def checks_unfinished(ctx):
    return [i for i, (v, y) in enumerate(check_jobs(ctx)) if not (safedfl_dir(ctx, v, y) / "summary.json").exists()]


def variant_settings(ctx, v):
    """All settings of one run: the main SAFEDFL_VARIANTS settings, the variant's fit weight and any check override."""
    s2 = ctx.cfg["stage2"]
    st = dict(SAFEDFL_SETTINGS, lam_F=1.0, lr=s2["lr"], gradnorm=True, seed=0, init_scale=None)
    if v in SAFEDFL_VARIANTS:
        st.update(SAFEDFL_VARIANTS[v])
    else:
        st.update(SAFEDFL_CHECKS[v])
    return st


# ------------------------------------------------------------------------------ one variant x refit
def step_robust_safedfl(ctx, task: int):
    return _run_safedfl(ctx, *safedfl_jobs(ctx)[task])


def step_robust_safedfl_checks(ctx, task: int):
    return _run_safedfl(ctx, *check_jobs(ctx)[task])


def _run_safedfl(ctx, v, y):
    from .data import build_month_data, feature_columns
    from .pipeline import _refit_inputs
    from .predictor import MLP, Ensemble
    from .train import Stage2, evaluate_fit, mu_dict
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    st = variant_settings(ctx, v)
    out = safedfl_dir(ctx, v, y)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        _log(f"{v}, refit {y}: already finished")
        return 0
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, y)
    cdir = ctx.res / "refits" / str(y) / "common"
    common = json.loads((cdir / "common.json").read_text())
    s2 = ctx.cfg["stage2"]
    TRAIN_ALL = list(period_months(design, "train"))
    x_cols, z_cols = feature_columns(panel)
    md, _ = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols, z_cols)
    model = Ensemble([MLP(common["n_in"]) for _ in ctx.cfg["stage1"]["seeds"]])
    model.load_state_dict(torch.load(cdir / "stage1_ensemble.pt"))
    k0 = float(common["kappa"] if st["init_scale"] is None else st["init_scale"])
    model.set_scale(k0, learn=True)
    lb = common["Lb"] if common["Lb"] == "full" else int(common["Lb"])
    torch.manual_seed(int(st["seed"]))
    trainer = Stage2(model, md, bt, TRAIN_ALL, list(period_months(design, "valid")), tp, common["gamma"], Lb=lb,
                     lam_E=st["lam_E"], lam_S=st["lam_S"], wd=st["wd"], lr=st["lr"], gradnorm=st["gradnorm"],
                     alpha=s2["alpha"], b_prior=ctx.b_prior(), starts_per_epoch=s2["starts_per_epoch"], smooth=s2["smooth"],
                     seed=int(st["seed"]), trainable=st["trainable"], lam_F=st["lam_F"], log=_log)
    _log(f"{v}, refit {y}: settings {st}; start scale {k0} (learned); "
         f"gamma {common['gamma']:.3f}; {len(trainer.starts)} block starts ({s2['starts_per_epoch']} per epoch), "
         f"Lb {trainer.Lb}, blocks of {trainer.Le + trainer.Ls} months")
    done = trainer.fit(max_epochs=s2["max_epochs"], patience=s2["patience"], time_budget_min=ctx.cfg["time_budget_min"],
                       ckpt=out / "checkpoint.pt")
    pd.DataFrame(trainer.epochs).to_csv(out / "epochs.csv", index=False)
    pd.DataFrame(trainer.steps).to_csv(out / "steps.csv", index=False)
    if not done:
        _log("time budget reached: the job will continue from the checkpoint when started again")
        return INCOMPLETE
    model.load_state_dict(trainer.best_state)
    torch.save(trainer.best_state, out / "best_model.pt")
    trainer.roll_train()
    val, vpath = trainer.evaluate_val()
    vpath.to_csv(out / "validation_path.csv")
    fit_tr = evaluate_fit(model, md, trainer.months)["rnc"].mean()
    fit_va = evaluate_fit(model, md, trainer.val)["rnc"].mean()
    fm = sorted(set(trainer.val) | {t for t in test_months(design) if t in bt.sigmas})
    pickle.dump({str(t): x for t, x in mu_dict(model, md, fm).items()}, open(out / "mu.pkl", "wb"))
    summary = dict(variant=v, refit=y, settings=st, best_epoch=trainer.best_epoch,
                   epochs_run=trainer.epoch, criterion=trainer.best_val, validation=val,
                   two_stage_val_utility_tuned=common["two_stage_val_utility_tuned"],
                   val_gain_vs_two_stage=float(val["utility"] - common["two_stage_val_utility_tuned"]),
                   train_rnc=float(fit_tr), val_rnc=float(fit_va), stage1_val_rnc=common["stage1_val_rnc"],
                   scale_start=k0, scale_final=trainer._scale(), Lb=str(trainer.Lb))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    try:
        (out / "checkpoint.pt").unlink()           # large; the best model is kept
    except OSError:
        pass
    _log(f"finished: best epoch {trainer.best_epoch}; validation utility {val['utility']:.5f} "
         f"(two-stage {common['two_stage_val_utility_tuned']:.5f}); scale {trainer._scale():.2f}")
    return 0


# ------------------------------------------------------------------------------ evaluation
def step_safedfl_eval(ctx):
    from .scaling_rules import diagnostics
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = safedfl_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} end-to-end runs are not finished: tasks {todo}")
        return 2
    rob = ctx.res / "robustness"
    out = rob / "safe_dfl"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    g_build = {t: gamma[t] for t in warm + test}
    bs = ctx.cfg["bootstrap"]
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    paths, mus = {}, {}
    for v in SAFEDFL_VARIANTS:
        mus[v] = {y: pickle.load(open(safedfl_dir(ctx, v, y) / "mu.pkl", "rb")) for y in years}
        paths[v] = run_path(bt, mus[v], owner, g_build, warm, test)
        paths[v].to_csv(out / f"path_{v}.csv")
        _log(f"{v}: test path done")
    for n in ("ei_dfl", "dfl_no_pricing", "s_pto", "pto"):
        f = ctx.res / "evaluation" / f"path_{n}.csv"
        if f.exists():
            p = pd.read_csv(f, index_col=0)
            p.index = pd.PeriodIndex(p.index.astype(str), freq="M")
            paths[n] = p
    new = list(SAFEDFL_VARIANTS)
    R = pd.DataFrame({v: paths[v]["r_net"] for v in new})
    for n in ("s_pto", "ei_dfl", "dfl_no_pricing", "pto", "market_ew", "market_tvw"):
        R[n] = main[n]
    R.to_csv(out / "safedfl_returns.csv")
    tab = summarise(R[new + ["s_pto", "ei_dfl", "pto", "market_ew"]], paths, g_ret, bs)
    vs_ei = {v: summarise(R[[v, "ei_dfl"]], paths, g_ret, bs, ref="ei_dfl").set_index("strategy").loc[v] for v in new}
    for k in ("mean_diff_ann", "mean_diff_t_nw", "sharpe_diff", "sharpe_diff_p_boot"):
        tab[f"vs_ei_dfl_{k}"] = tab["strategy"].map(lambda n: vs_ei[n][f"vs_ei_dfl_{k}"] if n in vs_ei else np.nan)
    tab["corr_with_s_pto"] = tab["strategy"].map(lambda n: float(R[n].corr(R["s_pto"])))
    tab.to_csv(out / "safedfl_summary.csv", index=False)
    for _, r in tab.iterrows():
        _log(f"{r['strategy']}: Sharpe {r['sharpe']:.3f}")

    # Sharpe ratio by refit window and sub-period
    rows = []
    for y in years:
        win = [t + 1 for t in test_months(designs[y]) if t + 1 in R.index]
        for n in R:
            x = R.loc[win, n]
            rows.append(dict(refit=y, strategy=n, mean_ann=12 * x.mean(), sharpe=float(np.sqrt(12) * x.mean() / x.std())))
    pd.DataFrame(rows).to_csv(out / "safedfl_by_refit.csv", index=False)

    # forecast accuracy: does training through the portfolio layer change the ranking skill?
    ic_rows = []
    s1 = {y: pickle.load(open(ctx.res / "refits" / str(y) / "common" / "mu_stage1.pkl", "rb")) for y in years}
    for t in test:
        y = owner[t]
        ex = bt.P[t].loc[list(bt.sigmas[t][0]), "exret_next"].values.astype(float)
        d = dict(month=str(t), refit=y, stage1=_ic(s1[y][str(t)], ex))
        for v in new:
            d[v] = _ic(mus[v][y][str(t)], ex)
        ic_rows.append(d)
    ic = pd.DataFrame(ic_rows)
    ic.to_csv(out / "safedfl_monthly_ic.csv", index=False)
    ic_sum = ic.drop(columns="month").groupby("refit").mean()
    ic_sum.loc["all"] = ic.drop(columns=["month", "refit"]).mean()
    ic_sum.to_csv(out / "safedfl_ic_summary.csv")

    # training record of every run
    pd.DataFrame([json.loads((safedfl_dir(ctx, v, y) / "summary.json").read_text()) for v in new for y in years]) \
        .drop(columns=["settings"]).to_csv(out / "safedfl_training.csv", index=False)
    diagnostics(ctx, R, paths, out / "diagnostics")

    z = rob.parent / "safedfl_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.glob("*.csv")) + sorted((out / "diagnostics").glob("*.csv")):
            f.write(p, p.relative_to(rob.parent))
        for v in new:
            for y in years:
                for name in ("summary.json", "epochs.csv"):
                    p = safedfl_dir(ctx, v, y) / name
                    if p.exists():
                        f.write(p, p.relative_to(rob.parent))
    _log(f"end-to-end DFL benchmark finished; {z} written")
    return 0


# ------------------------------------------------------------------------------ frictions for the SAFEDFL_VARIANTS portfolio
def step_safedfl_frictions(ctx):
    """Trading-friction and capacity scenarios (as robust-frictions) for SAFE-DFL, the tuned two-stage portfolio
    and EI-DFL with their learned forecasts fixed; also the turnover and cost of the two market portfolios."""
    from . import testports
    from .pipeline import load_inputs
    from .robust import SCENARIOS, load_mu, scenario_backtest
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = safedfl_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} end-to-end runs are not finished: tasks {todo}")
        return 2
    rob = ctx.res / "robustness"
    out = rob / "safedfl_frictions"
    out.mkdir(parents=True, exist_ok=True)
    panel, panel_P, bt0, tp0 = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt0)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    bs = ctx.cfg["bootstrap"]
    mus = {"safe_dfl": {y: pickle.load(open(safedfl_dir(ctx, "safe_dfl", y) / "mu.pkl", "rb")) for y in years}}
    for n in ("s_pto", "ei_dfl"):
        mus[n] = {y: load_mu(ctx.res / "refits" / str(y) / "common", ctx.res / "refits" / str(y) / f"{n}_seed0", n,
                             commons[y]["kappa"]) for y in years}
    strats = list(mus)
    rows = []
    for name, sc in SCENARIOS.items():
        f = out / f"{name}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
            continue
        t0 = time.time()
        bt = scenario_backtest(ctx, bt0, panel_P, sc)
        paths = {n: run_path(bt, mus[n], owner, gamma, warm, test) for n in strats}
        net, gross, turn = testports.build(panel_P, bt, warm + test)
        keep = [t for t in test if t in net.index]
        if name == "base":
            cst = (gross.loc[keep, ["ew", "tvw"]] - net.loc[keep, ["ew", "tvw"]]).mean() * 1e4
            pd.DataFrame({"turnover_m": turn.loc[keep, ["ew", "tvw"]].mean(), "cost_bp_m": cst}).to_csv(out / "benchmark_turnover_cost.csv")
        net = net.loc[keep]
        net.index = net.index + 1
        R = pd.DataFrame({n: paths[n]["r_net"] for n in strats} | {"market_ew": net["ew"], "market_tvw": net["tvw"]})
        R.to_csv(out / f"returns_{name}.csv")
        tab = summarise(R, paths, g_ret, bs, ref="safe_dfl")
        tab.insert(0, "scenario", name)
        tab.to_csv(f, index=False)
        rows.append(tab)
        _log(f"scenario {name} ({time.time() - t0:.0f}s): SAFE-DFL Sharpe {tab.set_index('strategy').loc['safe_dfl', 'sharpe']:.3f}")
    pd.concat(rows).to_csv(out / "summary.csv", index=False)
    z = rob.parent / "safedfl_frictions_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as fz:
        for p in sorted(out.glob("*.csv")):
            fz.write(p, p.relative_to(rob.parent))
    _log(f"SAFEDFL_VARIANTS friction scenarios finished; {z} written")
    return 0


# ------------------------------------------------------------------------------ evaluation of the checks
def step_safedfl_checks_eval(ctx):
    from .scaling_rules import diagnostics
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = checks_unfinished(ctx) + [i for i in safedfl_unfinished(ctx) if safedfl_jobs(ctx)[i][0] == "safe_dfl"]
    if todo:
        _log(f"{len(todo)} runs are not finished (check tasks and the main safe_dfl run): {todo}")
        return 2
    rob = ctx.res / "robustness"
    out = rob / "safedfl_checks"
    out.mkdir(parents=True, exist_ok=True)
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    g_build = {t: gamma[t] for t in warm + test}
    bs = ctx.cfg["bootstrap"]
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    names = ["safe_dfl"] + list(SAFEDFL_CHECKS)
    paths, mus = {}, {}
    for v in names:
        f = rob / "safe_dfl" / f"path_{v}.csv"
        mus[v] = {y: pickle.load(open(safedfl_dir(ctx, v, y) / "mu.pkl", "rb")) for y in years}
        if v == "safe_dfl" and f.exists():
            p = pd.read_csv(f, index_col=0); p.index = pd.PeriodIndex(p.index.astype(str), freq="M")
        else:
            p = run_path(bt, mus[v], owner, g_build, warm, test)
            p.to_csv(out / f"path_{v}.csv")
        paths[v] = p
        _log(f"{v}: test path done")
    f = ctx.res / "evaluation" / "path_s_pto.csv"
    p = pd.read_csv(f, index_col=0); p.index = pd.PeriodIndex(p.index.astype(str), freq="M")
    paths["s_pto"] = p
    R = pd.DataFrame({v: paths[v]["r_net"] for v in names})
    for n in ("s_pto", "market_ew"):
        R[n] = main[n]
    R.to_csv(out / "checks_returns.csv")
    tab = summarise(R[names + ["s_pto", "market_ew"]], paths, g_ret, bs)
    vs = {v: summarise(R[[v, "safe_dfl"]], paths, g_ret, bs, ref="safe_dfl").set_index("strategy").loc[v] for v in SAFEDFL_CHECKS}
    for k in ("mean_diff_ann", "mean_diff_t_nw", "sharpe_diff", "sharpe_diff_p_boot"):
        tab[f"vs_safe_dfl_{k}"] = tab["strategy"].map(lambda n: vs[n][f"vs_safe_dfl_{k}"] if n in vs else np.nan)
    tab.to_csv(out / "checks_summary.csv", index=False)
    for _, r in tab.iterrows():
        _log(f"{r['strategy']}: Sharpe {r['sharpe']:.3f}")
    rows = []
    for y in years:
        win = [t + 1 for t in test_months(designs[y]) if t + 1 in R.index]
        for n in R:
            x = R.loc[win, n]
            rows.append(dict(refit=y, strategy=n, sharpe=float(np.sqrt(12) * x.mean() / x.std())))
    pd.DataFrame(rows).to_csv(out / "checks_by_refit.csv", index=False)
    pd.DataFrame([json.loads((safedfl_dir(ctx, v, y) / "summary.json").read_text()) for v in names for y in years]) \
        .drop(columns=["settings"]).to_csv(out / "checks_training.csv", index=False)
    diagnostics(ctx, R, paths, out / "diagnostics")
    z = rob.parent / "safedfl_checks_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as fz:
        for p in sorted(out.glob("*.csv")) + sorted((out / "diagnostics").glob("*.csv")):
            fz.write(p, p.relative_to(rob.parent))
        for v in SAFEDFL_CHECKS:
            for y in years:
                for name in ("summary.json", "epochs.csv"):
                    p = safedfl_dir(ctx, v, y) / name
                    if p.exists():
                        fz.write(p, p.relative_to(rob.parent))
    _log(f"checks of the proposed method finished; {z} written")
    return 0
