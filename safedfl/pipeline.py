"""Main pipeline steps (command line: python run.py <step> [options]).

  check         environment, data files and tests
  tune-common   development data: Stage 1, gamma, two-stage scale, burn-in, test portfolios
  tune          development data: Stage 2 for one grid configuration and seed      (job array)
  select        pick the configuration by validation utility and FREEZE it (unlocks the test data)
  prepare       full-period risk and cost inputs and test portfolios               (needs the freeze)
  refit-common  one refit year: Stage 1, gamma, two-stage scale, burn-in            (job array)
  refit         one refit year x model (ei_dfl or dfl_no_pricing) x seed: Stage 2   (job array)
  evaluate      out-of-sample paths, statistics, tests, and main_results.zip

Each step writes into output/. A step that is cut off by the time limit exits with code 3
and can simply be started again: training resumes from its checkpoint.
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import testports
from .backtest import DUST, Backtest, calibrate_gamma
from .costs import CRORE
from .data import build_month_data, feature_columns, period_months
from .evaluate import compare, perf, pricing_test, subperiods
from .predictor import MLP, Ensemble
from .prepare import bias_statistic, build_costs, build_risk, cstat_series, load_daily, trading_days
from .schedule import check_schedule, load_full_panel, refit_design, require_frozen, test_months, write_frozen
from .holdout import step_holdout_lock
from .scaling_rules import fair_jobs, step_fair_eval, step_robust_fair
from .finetune import check_jobs, safedfl_jobs, step_safedfl_checks_eval, step_safedfl_eval, step_safedfl_frictions, step_robust_safedfl, step_robust_safedfl_checks
from .stage1_alternatives import s1_jobs, step_robust_stage1, step_stage1_eval
from .robust import ablation_jobs, param_jobs, step_ablation_eval, step_robust_ablation, step_robust_eval, step_robust_frictions, step_robust_params
from .ei_dfl import run_meta, walk_forward_forecasts
from .train import Stage2, burnin_test, ew_start, evaluate_fit, mu_dict, stage1

INCOMPLETE = 3


# =============================================================================== set-up
class Ctx:
    def __init__(self, project: Path, config: Path | None = None):
        self.project = Path(project).resolve()
        self.cfg = json.loads(Path(config or self.project / "config" / "pipeline.json").read_text())
        self.proc = self.project / "data" / "processed"
        self.macro = self.project / "data" / "raw" / "macro"
        self.ref = self.project / "data" / "raw" / "reference"
        self.res = self.project / "output"
        for d in ["tuning", "full_inputs", "refits", "evaluation", "logs"]:
            (self.res / d).mkdir(parents=True, exist_ok=True)
        self.design = json.loads((self.proc / "design.json").read_text())
        self.frozen_path = self.res / "frozen_config.json"
        self.dev_panel = self.proc / "model_panel_dev.parquet"
        threads = int(os.environ.get("SLURM_CPUS_PER_TASK", self.cfg.get("torch_threads", 2)))
        torch.set_num_threads(max(1, threads))

    def b_prior(self):
        mu0, T0 = self.cfg["stage2"]["b_prior"]
        return (float(mu0), float("inf") if str(T0) == "inf" else float(T0))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _period_index(df):
    df["month"] = pd.PeriodIndex(df["month"].astype(str), freq="M")
    return df


def load_inputs(ctx: Ctx, kind: str):
    """Panel, Backtest and test-portfolio returns for 'dev' or 'full'."""
    if kind == "dev":
        panel = _period_index(pd.read_parquet(ctx.dev_panel))
        sigmas = pickle.load(open(ctx.proc / "risk_dev.pkl", "rb"))
        costs = _period_index(pd.read_parquet(ctx.proc / "cost_inputs_dev.parquet"))
    else:
        require_frozen(ctx.frozen_path, ctx.dev_panel)
        fi = ctx.res / "full_inputs"
        panel = load_full_panel(ctx.proc / "model_panel_FULL_LOCKED.parquet", ctx.cfg["last_target"])
        sigmas = pickle.load(open(fi / "risk_full.pkl", "rb"))
        costs = _period_index(pd.read_parquet(fi / "cost_inputs_full.parquet"))
    aum_t = pd.read_csv(ctx.proc / "phase2_check" / "aum_by_month.csv", index_col=0)
    aum_t.index = pd.PeriodIndex(aum_t.index.astype(str), freq="M")
    months_all = pd.period_range(panel["month"].min(), panel["month"].max(), freq="M")
    cstat = cstat_series(months_all, ctx.ref / "cost_schedule.csv")
    aum = (aum_t["aum_scaled_crore"] * CRORE).reindex(months_all).ffill().bfill()
    panel_P = panel[panel["in_P"]]
    bt = Backtest(panel_P, sigmas, costs, cstat, aum)
    tp_file = ctx.res / ("tuning/test_portfolios_net_dev.csv" if kind == "dev" else "full_inputs/test_portfolios_net_full.csv")
    tp = pd.read_csv(tp_file, index_col=0) if tp_file.exists() else None
    if tp is not None:
        tp.index = pd.PeriodIndex(tp.index.astype(str), freq="M")
    return panel, panel_P, bt, tp


def iima_vol(ctx: Ctx, ret_months):
    f = ctx.macro / "iima_ff4_monthly.csv"
    if not f.exists():
        return None
    ff = pd.read_csv(f)
    ff.index = pd.PeriodIndex(ff["Date"].astype(str).str[:7], freq="M")
    mf = (pd.to_numeric(ff["MF"], errors="coerce") / 100).reindex(ret_months).dropna()
    v = float(mf.std() * np.sqrt(12))
    return v if len(mf) >= 24 and 0.05 < v < 1.0 else None


def path_stats(p: pd.DataFrame, gamma: float) -> dict:
    r = p["r_net"]
    return dict(utility=float(r.mean() - 0.5 * gamma * r.var(ddof=0)), sharpe=float(np.sqrt(12) * r.mean() / r.std()),
                mean_ann=float(12 * r.mean()), vol_ann=float(np.sqrt(12) * r.std()), turnover=float(p["turnover"].mean()),
                cost_bp=float(1e4 * p["cost"].mean()), holdings=float(p["n_hold"].median()), cash=float(p["cash"].mean()))


def carry(W, last):
    return dict(w=W[last]["w"][W[last]["w"] > DUST], w0=W[last]["w0"], prev_t=last)


# =============================================================================== common (per design)
def run_common(ctx: Ctx, design: dict, panel, panel_P, bt, tp, out: Path, forecast_months=()):
    """Stage 1, gamma, two-stage scale and burn-in for one training/validation split."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "common.json").exists():
        log(f"{out.name}: common step already done")
        return json.loads((out / "common.json").read_text())
    s1 = ctx.cfg["stage1"]
    TRAIN = [t for t in period_months(design, "train") if t in bt.sigmas]
    VALID = [t for t in period_months(design, "valid") if t in bt.sigmas]
    TRAIN_ALL = list(period_months(design, "train"))
    x_cols, z_cols = feature_columns(panel)
    md, zstats = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols, z_cols)
    n_in = md[TRAIN_ALL[0]].X.shape[1]
    log(f"{out.name}: training {TRAIN[0]}..{TRAIN[-1]} ({len(TRAIN)} months with risk), validation {VALID[0]}..{VALID[-1]}")

    t0 = time.time()
    if (out / "stage1_ensemble.pt").exists():      # robustness runs: reuse the frozen Stage 1 of the main run
        model1 = Ensemble([MLP(n_in) for _ in s1["seeds"]])
        model1.load_state_dict(torch.load(out / "stage1_ensemble.pt"))
        hist = pd.DataFrame()
        log("Stage 1 reused from stage1_ensemble.pt (not retrained)")
    else:
        model1, hist = stage1(md, TRAIN_ALL, VALID, n_in, seeds=tuple(s1["seeds"]), wd=s1["wd"],
                              max_epochs=s1["max_epochs"], patience=s1["patience"], log=log)
        torch.save(model1.state_dict(), out / "stage1_ensemble.pt")
    fit = pd.DataFrame({"train": evaluate_fit(model1, md, TRAIN_ALL).mean(), "validation": evaluate_fit(model1, md, VALID).mean()})
    fit.to_csv(out / "stage1_fit.csv"); hist.to_csv(out / "stage1_history.csv", index=False)
    log(f"Stage 1 ({time.time() - t0:.0f}s): validation RNC {fit.loc['rnc', 'validation']:.4f}")

    mu1 = mu_dict(model1, md, TRAIN + VALID)
    target = iima_vol(ctx, [t + 1 for t in TRAIN])
    bm = "IIMA market factor"
    if target is None:
        r = panel_P[panel_P["month"].isin(TRAIN)].groupby("month").apply(lambda g: np.average(g["ret_next"].fillna(0), weights=g["tv_3m"]))
        target, bm = float(r.std() * np.sqrt(12)), "traded-value-weighted top 200"
    rule = ctx.cfg.get("gamma_rule", "vol_target")
    if rule == "implied":
        # v2: market-implied risk aversion gamma = mu0 / var(market), training months, monthly units.
        # mu0 is the ex-ante monthly premium of the SDF prior, so gamma and the SDF coefficient b agree.
        mu0 = ctx.b_prior()[0]
        gamma = float(mu0 / (target / np.sqrt(12)) ** 2)
        vol_at = float(bt.run(mu1, gamma, TRAIN)[0]["exante_vol"].median())
        log(f"gamma {gamma:.4f} = market-implied (premium {mu0:.4f}/month, {bm} volatility {target:.3f}); "
            f"median ex-ante portfolio volatility at this gamma {vol_at:.3f}")
    else:
        gamma, vol_at = calibrate_gamma(bt, mu1, target, TRAIN, log=log)
        log(f"gamma {gamma:.4f} (target {target:.3f}, {bm})")

    last = TRAIN[-1]
    rows = []
    for k in ctx.cfg["kappa_grid"]:
        mk = {t: m.mean() + k * (m - m.mean()) for t, m in mu1.items()}
        ptk, Wk = bt.run(mk, gamma, TRAIN, keep_weights=True, start=ew_start(md, TRAIN[0]))
        pvk, _ = bt.run(mk, gamma, VALID, start=carry(Wk, last))
        rows.append(dict(kappa=k, **{f"train_{a}": b for a, b in path_stats(ptk.iloc[12:], gamma).items()},
                         **{f"val_{a}": b for a, b in path_stats(pvk, gamma).items()}))
    scale = pd.DataFrame(rows).set_index("kappa")
    kappa = int(scale["val_utility"].idxmax())
    scale.to_csv(out / "two_stage_scale_tuning.csv")
    log(f"two-stage scale: {kappa}x (validation utility {scale.loc[kappa, 'val_utility']:.4f}; 1x {scale.loc[1, 'val_utility']:.4f})")

    lbs = tuple(ctx.cfg["burnin"]["lengths"])
    LB, med, turn, tab = burnin_test(model1, md, bt, TRAIN, gamma, Lbs=lbs)
    tab.to_csv(out / "burnin_test.csv", index=False)
    lb_used, capped = LB, False
    if LB == "full" and len(TRAIN) > ctx.cfg["burnin"]["full_max_months"]:
        lb_used, capped = int(ctx.cfg["burnin"]["cap"]), True
    log(f"burn-in test: {LB} -> using {lb_used}" + (" (capped: full roll-forward too long)" if capped else ""))

    fm = sorted(set(VALID) | {t for t in forecast_months if t in bt.sigmas})
    pickle.dump({str(t): v for t, v in mu_dict(model1, md, fm).items()}, open(out / "mu_stage1.pkl", "wb"))
    if ctx.cfg.get("method") == "meta":
        m4 = ctx.cfg["meta"]
        t0 = time.time()
        wf = walk_forward_forecasts(panel, bt, TRAIN_ALL, s1, m4["init_months"], m4["step_months"], log,
                                    cache=out / "mu_walk_forward.pkl")
        log(f"walk-forward out-of-sample forecasts for {len(wf)} training months ({time.time() - t0:.0f}s)")
    common = dict(design={k: str(v) for k, v in design.items()}, gamma=gamma, gamma_target=target, gamma_benchmark=bm,
                  kappa=kappa, burnin_test=str(LB), burnin_median_distance={str(k): float(v) for k, v in med.items()},
                  burnin_turnover=float(turn), Lb=lb_used, Lb_capped=capped, n_in=n_in, n_train=len(TRAIN), n_valid=len(VALID),
                  stage1_val_rnc=float(fit.loc["rnc", "validation"]), stage1_train_rnc=float(fit.loc["rnc", "train"]),
                  two_stage_val_utility_1x=float(scale.loc[1, "val_utility"]),
                  two_stage_val_utility_tuned=float(scale.loc[kappa, "val_utility"]), z_stats=zstats)
    (out / "common.json").write_text(json.dumps(common, indent=1, default=str))
    return common


# =============================================================================== Stage 2 (per design x config x seed)
def run_stage2(ctx: Ctx, design: dict, panel, bt, tp, common_dir: Path, out: Path, conf: dict, seed: int,
               forecast_months=(), time_budget_min=None):
    if ctx.cfg.get("method") == "meta":          # version 4: meta-learned decision calibration
        return run_meta(ctx, design, panel, bt, tp, common_dir, out, conf, seed, forecast_months=forecast_months, log=log)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        log(f"{out.name}: already finished")
        return 0
    common = json.loads((common_dir / "common.json").read_text())
    s2 = ctx.cfg["stage2"]
    TRAIN_ALL = list(period_months(design, "train"))
    x_cols, z_cols = feature_columns(panel)
    md, _ = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols, z_cols)
    model = Ensemble([MLP(common["n_in"]) for _ in ctx.cfg["stage1"]["seeds"]])
    model.load_state_dict(torch.load(common_dir / "stage1_ensemble.pt"))
    if s2.get("init_scale") == "kappa":
        model.set_scale(common["kappa"], learn=bool(s2.get("learn_scale", True)))
        log(f"Stage 2 starts from the tuned two-stage model: forecast scale {common['kappa']}x"
            + (" (learned)" if s2.get("learn_scale", True) else " (fixed)"))
    lb = common["Lb"] if common["Lb"] == "full" else int(common["Lb"])
    trainer = Stage2(model, md, bt, list(period_months(design, "train")), list(period_months(design, "valid")), tp,
                     common["gamma"], Lb=lb, lam_E=conf["lam_E"], lam_S=conf["lam_S"], wd=conf["wd"], lr=s2["lr"],
                     alpha=s2["alpha"], b_prior=ctx.b_prior(), starts_per_epoch=s2["starts_per_epoch"], smooth=s2["smooth"],
                     seed=seed, trainable=s2.get("trainable", "all"), l2sp=float(conf.get("l2sp", 0.0)), log=log)
    log(f"{out.name}: {len(trainer.starts)} block starts (using {s2['starts_per_epoch']} per epoch), Lb {trainer.Lb}, "
        f"Le {trainer.Le}, Ls {trainer.Ls}; config {conf}")
    budget = time_budget_min or ctx.cfg["time_budget_min"]
    done = trainer.fit(max_epochs=s2["max_epochs"], patience=s2["patience"], time_budget_min=budget, ckpt=out / "checkpoint.pt")
    pd.DataFrame(trainer.epochs).to_csv(out / "epochs.csv", index=False)
    pd.DataFrame(trainer.steps).to_csv(out / "steps.csv", index=False)
    if not done:
        log("time budget reached: run the same command again to continue")
        return INCOMPLETE
    model.load_state_dict(trainer.best_state)
    torch.save(trainer.best_state, out / "best_model.pt")
    trainer.roll_train()
    v, vpath = trainer.evaluate_val()
    vpath.to_csv(out / "validation_path.csv")
    fm = sorted(set(trainer.val) | {t for t in forecast_months if t in bt.sigmas})
    pickle.dump({str(t): x for t, x in mu_dict(model, md, fm).items()}, open(out / "mu.pkl", "wb"))
    summary = dict(config=conf, seed=seed, criterion=trainer.best_val, best_epoch=trainer.best_epoch, epochs_run=trainer.epoch,
                   validation=v, Lb=str(trainer.Lb), Ls=trainer.Ls, block_starts=len(trainer.starts),
                   scale_start=float(common["kappa"]) if s2.get("init_scale") == "kappa" else 1.0, scale_final=trainer._scale())
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"finished: smoothed validation utility {trainer.best_val:.5f} at epoch {trainer.best_epoch}")
    return 0


# =============================================================================== steps
MAX_MONTHLY_RETURN = 3.0     # +300% in one month for a top-200 stock: treated as a data error
# moves above the limit that were checked against news reports and are genuine (sid, return month)
VERIFIED_GENUINE = {("INE011A01019", "2007-11")}   # Essar Oil, refinery rally: Rs 53.75 (26 Oct) to Rs 221.75 (27 Nov 2007)


def data_sanity(panel_file, limit: float = MAX_MONTHLY_RETURN):
    """Stocks in P_t whose next-month return exceeds `limit` (or is below -100%). None if the file is missing."""
    if not Path(panel_file).exists():
        return None
    p = pd.read_parquet(panel_file, columns=["sid", "symbol", "month", "in_P", "ret_next"])
    p = p[p["in_P"].astype(bool)]
    bad = p[(p["ret_next"] > limit) | (p["ret_next"] < -1.0)].copy()
    bad["return_month"] = (pd.PeriodIndex(bad["month"].astype(str), freq="M") + 1).astype(str)
    bad = bad[np.array([(str(s), m) not in VERIFIED_GENUINE for s, m in zip(bad["sid"], bad["return_month"])], dtype=bool)]
    return bad[["symbol", "sid", "return_month", "ret_next"]].sort_values("return_month").reset_index(drop=True)


def step_check(ctx: Ctx):
    need = ["model_panel_dev.parquet", "model_panel_FULL_LOCKED.parquet", "daily_returns.parquet", "macro_monthly.parquet",
            "design.json", "risk_dev.pkl", "cost_inputs_dev.parquet", "phase2_check/aum_by_month.csv"]
    missing = [f for f in need if not (ctx.proc / f).exists()]
    if not (ctx.macro / "iima_ff4_monthly.csv").exists():
        missing.append("raw/macro/iima_ff4_monthly.csv")
    for f in need:
        p = ctx.proc / f
        if p.exists():
            log(f"ok  {f} ({p.stat().st_size / 1e6:.1f} MB)")
    if missing:
        log(f"MISSING: {missing}")
        return 1
    bad = data_sanity(ctx.proc / "model_panel_FULL_LOCKED.parquet")
    if bad is not None and len(bad):
        log("DATA CHECK FAILED: implausible monthly returns of stocks in P_t (corporate-action errors, e.g. ZEEL 2014-03).\n"
            + bad.to_string(index=False)
            + "\nThese are the old (version 1) data. Rebuild the data with the corrected corporate actions, copy them here, then run again.")
        return 1
    log("data check: no implausible monthly returns in P_t")
    tab = check_schedule(ctx.design, ctx.cfg["refit_years"], ctx.cfg["last_target"])
    log("refit schedule:\n" + tab.to_string(index=False))
    import cvxpy, clarabel  # noqa: F401
    log(f"python {sys.version.split()[0]}, torch {torch.__version__}, cvxpy {cvxpy.__version__}, threads {torch.get_num_threads()}")
    return 0


def step_tune_common(ctx: Ctx):
    panel, panel_P, bt, tp = load_inputs(ctx, "dev")
    if tp is None:
        TRAIN = [t for t in period_months(ctx.design, "train") if t in bt.sigmas]
        VALID = [t for t in period_months(ctx.design, "valid") if t in bt.sigmas]
        net, gross, turn = testports.build(panel_P, bt, TRAIN + VALID)
        net.to_csv(ctx.res / "tuning" / "test_portfolios_net_dev.csv")
        tp = net
    run_common(ctx, ctx.design, panel, panel_P, bt, tp, ctx.res / "tuning" / "common")
    return 0


def grid(ctx):
    return [dict(g) for g in ctx.cfg["grid"]]


def tune_jobs(ctx):
    return [(g, s) for g in grid(ctx) for s in ctx.cfg["tuning_seeds"]]


def step_tune(ctx: Ctx, task: int):
    conf, seed = tune_jobs(ctx)[task]
    panel, panel_P, bt, tp = load_inputs(ctx, "dev")
    c = dict(conf); name = c.pop("name")
    return run_stage2(ctx, ctx.design, panel, bt, tp, ctx.res / "tuning" / "common", ctx.res / "tuning" / f"{name}_seed{seed}", c, seed)


def step_gate(ctx: Ctx):
    """v3 validation gate (pre-registered): the EI-DFL configuration that the freeze rule would pick
    must improve on its own starting model (epoch 0 = tuned two-stage) on validation: best epoch >= 1
    for every tuning seed, and a higher mean criterion than epoch 0. Uses development data only."""
    rows = []
    for conf, seed in tune_jobs(ctx):
        d = ctx.res / "tuning" / f"{conf['name']}_seed{seed}"
        sm = json.loads((d / "summary.json").read_text())
        ep = pd.read_csv(d / "epochs.csv")
        if sm.get("method") == "meta":      # v4: compare with the tuned two-stage on the same validation months
            c0 = float(sm["two_stage_val_utility_tuned"])
        else:
            r0 = ep.loc[ep["epoch"] == 0].iloc[0]
            c0 = float(r0["criterion"]) if "criterion" in ep and np.isfinite(r0["criterion"]) else float(r0["val_utility"])
        rows.append(dict(name=conf["name"], lam_E=conf["lam_E"], seed=seed, best_epoch=sm["best_epoch"],
                         criterion=sm["criterion"], criterion_epoch0=c0))
    tab = pd.DataFrame(rows)
    by = tab.groupby(["name", "lam_E"]).agg(criterion=("criterion", "mean"), criterion_epoch0=("criterion_epoch0", "mean"),
                                            min_best_epoch=("best_epoch", "min")).reset_index()
    by["gain"] = by["criterion"] - by["criterion_epoch0"]
    main = by[by["lam_E"] > 0].sort_values("criterion", ascending=False).iloc[0]
    passed = bool(main["min_best_epoch"] >= 1 and main["gain"] > 0)
    rec = dict(passed=passed, ei_dfl_candidate=main["name"], gain=float(main["gain"]),
               min_best_epoch=int(main["min_best_epoch"]), table=by.round(6).to_dict("records"))
    (ctx.res / "tuning" / "gate.json").write_text(json.dumps(rec, indent=1))
    log("validation gate (development data only):\n" + by.round(5).to_string(index=False))
    log(f"GATE {'PASSED' if passed else 'NOT PASSED'}: candidate {main['name']}, validation gain over its starting model "
        f"{main['gain']:+.5f}, smallest best epoch {int(main['min_best_epoch'])}")
    return 0 if passed else 2


def step_select(ctx: Ctx):
    rows = []
    for conf, seed in tune_jobs(ctx):
        f = ctx.res / "tuning" / f"{conf['name']}_seed{seed}" / "summary.json"
        if not f.exists():
            log(f"not finished: {f.parent.name}")
            return 1
        s = json.loads(f.read_text())
        rows.append(dict(name=conf["name"], seed=seed, l2sp=float(conf.get("l2sp", 0.0)), ridge=float(conf.get("ridge", 0.0)), **{k: conf[k] for k in ("wd", "lam_E", "lam_S")},
                         criterion=s["criterion"], best_epoch=s["best_epoch"], val_utility=s["validation"]["utility"],
                         val_sharpe=s["validation"]["sharpe"], val_turnover=s["validation"]["turnover"]))
    tab = pd.DataFrame(rows)
    by = tab.groupby(["name", "wd", "l2sp", "ridge", "lam_E", "lam_S"])[["criterion", "val_utility", "val_sharpe", "val_turnover", "best_epoch"]].mean().reset_index()
    common = json.loads((ctx.res / "tuning" / "common" / "common.json").read_text())
    log("tuning results (mean over seeds; criterion = best 3-epoch average of validation net utility):\n" + by.round(5).to_string(index=False))
    log(f"two-stage on validation: 1x {common['two_stage_val_utility_1x']:.5f}; tuned {common['kappa']}x {common['two_stage_val_utility_tuned']:.5f}")
    main = by[by["lam_E"] > 0].sort_values("criterion", ascending=False).iloc[0]
    abl = by[by["lam_E"] == 0].sort_values("criterion", ascending=False).iloc[0]
    log(f"would freeze: EI-DFL = {main['name']}; ablation without pricing = {abl['name']}")
    if getattr(ctx, "preview", False):
        log("preview only: nothing frozen. Run 'select' without --preview to freeze and unlock the test data.")
        return 0
    if ctx.cfg.get("gate") and not ctx.frozen_path.exists() and step_gate(ctx) != 0:
        log("validation gate not passed: nothing frozen, test data stay locked")
        return 2
    if ctx.frozen_path.exists():
        log("already frozen; the existing frozen_config.json is kept (delete it only if you deliberately restart the study)")
        return 0
    pick = lambda r: dict(name=r["name"], wd=float(r["wd"]), l2sp=float(r["l2sp"]), ridge=float(r["ridge"]),
                          lam_E=float(r["lam_E"]), lam_S=float(r["lam_S"]))
    tab.to_csv(ctx.res / "tuning" / "tuning_results_by_seed.csv", index=False)
    by.to_csv(ctx.res / "tuning" / "tuning_results.csv", index=False)
    rec = write_frozen(ctx.frozen_path, dict(ei_dfl=pick(main), dfl_no_pricing=pick(abl), stage1=ctx.cfg["stage1"],
                                             stage2=ctx.cfg["stage2"], refit_years=ctx.cfg["refit_years"],
                                             last_target=ctx.cfg["last_target"], test_seeds=ctx.cfg["test_seeds"],
                                             version=ctx.cfg.get("version", "v1"), gamma_rule=ctx.cfg.get("gamma_rule", "vol_target"),
                                             kappa_grid=ctx.cfg["kappa_grid"], method=ctx.cfg.get("method", "stage2"),
                                             meta=ctx.cfg.get("meta"), tuning_table=by.round(6).to_dict("records")), ctx.dev_panel)
    log(f"FROZEN: EI-DFL = {rec['ei_dfl']}; ablation without pricing = {rec['dfl_no_pricing']}")
    return 0


def step_prepare(ctx: Ctx):
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    fi = ctx.res / "full_inputs"
    panel = load_full_panel(ctx.proc / "model_panel_FULL_LOCKED.parquet", ctx.cfg["last_target"])
    end_ts = panel["month"].max().to_timestamp(how="end")
    log(f"full panel: {panel['month'].min()}..{panel['month'].max()} (formation months; targets to {ctx.cfg['last_target']})")
    daily = load_daily(ctx.proc / "daily_returns.parquet", end_ts)
    td = trading_days(daily)
    macro = pd.read_parquet(ctx.proc / "macro_monthly.parquet")
    if not isinstance(macro.index, pd.PeriodIndex):
        macro.index = pd.PeriodIndex(macro.index.astype(str), freq="M")
    if not (fi / "cost_inputs_full.parquet").exists():
        t0 = time.time()
        build_costs(daily, td).to_parquet(fi / "cost_inputs_full.parquet", index=False)
        log(f"costs built ({time.time() - t0:.0f}s)")
    if not (fi / "risk_full.pkl").exists():
        t0 = time.time()
        sigmas, info = build_risk(daily, panel, macro, td, log=log)
        pickle.dump(sigmas, open(fi / "risk_full.pkl", "wb"))
        info.to_csv(fi / "risk_info_full.csv")
        log(f"risk model: {len(sigmas)} months ({time.time() - t0:.0f}s)")
    del daily
    panel, panel_P, bt, _ = load_inputs(ctx, "full")
    bias = bias_statistic(panel_P, bt.sigmas)
    bias.to_csv(fi / "risk_bias_full.csv")
    test_from = pd.Period(ctx.design["valid_end"], "M")
    bias_test = bias_statistic(panel_P[panel_P["month"] >= test_from], {t: v for t, v in bt.sigmas.items() if t >= test_from})
    bias_test.to_csv(fi / "risk_bias_test_period.csv")
    log(f"bias statistic (equal-weighted): all {bias['equal-weighted']:.2f}, test period {bias_test['equal-weighted']:.2f}")
    if not (fi / "test_portfolios_net_full.csv").exists():
        t0 = time.time()
        net, gross, turn = testports.build(panel_P, bt, bt.months)
        net.to_csv(fi / "test_portfolios_net_full.csv"); gross.to_csv(fi / "test_portfolios_gross_full.csv")
        turn.to_csv(fi / "test_portfolios_turnover_full.csv")
        log(f"test portfolios ({time.time() - t0:.0f}s)")
    # consistency: full inputs must equal the development inputs on development months
    dev = pickle.load(open(ctx.proc / "risk_dev.pkl", "rb"))
    common = [t for t in dev if t in bt.sigmas][-12:]
    gap = max(float(np.abs(dev[t][1] - bt.sigmas[t][1]).max()) if dev[t][0] == bt.sigmas[t][0] else np.inf for t in common)
    log(f"check: largest difference between development and full covariance matrices, last 12 dev months: {gap:.2e}")
    (fi / "prepare_done.json").write_text(json.dumps({"dev_vs_full_max_abs_cov_diff": gap}, indent=1))
    return 0


def _refit_inputs(ctx, year):
    rec = require_frozen(ctx.frozen_path, ctx.dev_panel)
    design = refit_design(ctx.design, year, ctx.cfg["last_target"])
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    keep = pd.Period(design["test_last"], "M")
    panel = panel[panel["month"] <= keep]      # nothing after this refit's last test month is loaded
    return rec, design, panel, panel_P, bt, tp


def step_refit_common(ctx: Ctx, task: int):
    year = ctx.cfg["refit_years"][task]
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, year)
    run_common(ctx, design, panel, panel_P, bt, tp, ctx.res / "refits" / str(year) / "common", forecast_months=test_months(design))
    return 0


def refit_jobs(ctx):
    return [(y, m, s) for y in ctx.cfg["refit_years"] for m in ("ei_dfl", "dfl_no_pricing") for s in ctx.cfg["test_seeds"]]


def step_refit(ctx: Ctx, task: int):
    year, model, seed = refit_jobs(ctx)[task]
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, year)
    conf = {k: v for k, v in rec[model].items() if k != "name"}
    d = ctx.res / "refits" / str(year)
    return run_stage2(ctx, design, panel, bt, tp, d / "common", d / f"{model}_seed{seed}", conf, seed, forecast_months=test_months(design))


def step_evaluate(ctx: Ctx):
    rec = require_frozen(ctx.frozen_path, ctx.dev_panel)
    ev = ctx.res / "evaluation"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years = ctx.cfg["refit_years"]
    designs = {y: refit_design(ctx.design, y, ctx.cfg["last_target"]) for y in years}
    commons = {y: json.loads((ctx.res / "refits" / str(y) / "common" / "common.json").read_text()) for y in years}
    first = designs[years[0]]
    warm = [t for t in period_months(first, "valid") if t in bt.sigmas]
    test = [t for y in years for t in test_months(designs[y]) if t in bt.sigmas]
    owner = {t: years[0] for t in warm} | {t: y for y in years for t in test_months(designs[y])}
    gamma = {t: commons[owner[t]]["gamma"] for t in warm + test}

    def load_mu(y, name):
        if name in ("s_pto", "pto"):
            mu = pickle.load(open(ctx.res / "refits" / str(y) / "common" / "mu_stage1.pkl", "rb"))
            k = commons[y]["kappa"] if name == "s_pto" else 1
            return {k_: v.mean() + k * (v - v.mean()) for k_, v in mu.items()}
        seeds = [pickle.load(open(ctx.res / "refits" / str(y) / f"{name}_seed{s}" / "mu.pkl", "rb")) for s in ctx.cfg["test_seeds"]]
        return {k_: np.mean([sd[k_] for sd in seeds], axis=0) for k_ in seeds[0]}

    strategies = ["ei_dfl", "dfl_no_pricing", "s_pto", "pto"]
    paths, rets = {}, {}
    for name in strategies:
        mus = {y: load_mu(y, name) for y in years}
        mu = {t: mus[owner[t]][str(t)] for t in warm + test}
        p, _ = bt.run(mu, gamma, warm + test, start=_ew(bt, warm[0]))
        p = p.loc[test]
        p.index = p.index + 1                          # label by the month the return is earned
        paths[name] = p
        rets[name] = p["r_net"]
        p.to_csv(ev / f"path_{name}.csv")
        log(f"{name}: path done")
    tpn = tp.loc[[t for t in test if t in tp.index]].copy()
    tpn.index = tpn.index + 1
    for c in ["ew", "tvw"]:
        rets[f"market_{c}"] = tpn[c]
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    R = pd.DataFrame(rets)
    R.to_csv(ev / "monthly_net_excess_returns.csv")
    (1 + R).cumprod().to_csv(ev / "cumulative_wealth.csv")

    tab = pd.DataFrame({n: perf(R[n], g_ret, paths[n]["turnover"] if n in paths else None,
                                paths[n]["cost"] if n in paths else None) for n in R}).T
    tab.to_csv(ev / "performance_full_period.csv")
    log("out-of-sample performance (net of costs):\n" + tab.round(4).to_string())
    sub = []
    for lbl, (a, b) in subperiods(R.index).items():
        win = R.loc[pd.Period(a, "M"):pd.Period(b, "M")]
        for n in R:
            sub.append(dict(period=lbl, strategy=n, **perf(win[n], g_ret)))
    pd.DataFrame(sub).to_csv(ev / "performance_subperiods.csv", index=False)
    by_refit = []
    for y in years:
        win = [t + 1 for t in test_months(designs[y]) if t + 1 in R.index]
        for n in R:
            by_refit.append(dict(refit=y, strategy=n, **perf(R.loc[win, n], g_ret)))
    pd.DataFrame(by_refit).to_csv(ev / "performance_by_refit.csv", index=False)

    bs = ctx.cfg["bootstrap"]
    gbar = float(g_ret.mean())
    pairs = [("ei_dfl", "s_pto"), ("ei_dfl", "pto"), ("ei_dfl", "dfl_no_pricing"), ("dfl_no_pricing", "s_pto"),
             ("ei_dfl", "market_ew"), ("s_pto", "market_ew")]
    cmp = pd.DataFrame([dict(a=a, b=b, **compare(R[a], R[b], gbar, bs["draws"], bs["mean_block"])) for a, b in pairs])
    cmp.to_csv(ev / "paired_tests.csv", index=False)
    log("paired tests:\n" + cmp[["a", "b", "mean_diff_ann", "mean_diff_t_nw", "ce_diff_m", "ce_diff_p_boot", "sharpe_diff",
                                 "sharpe_diff_p_boot"]].round(4).to_string(index=False))
    mu0 = ctx.b_prior()[0]
    pt = pd.DataFrame({n: pricing_test(R[n], tpn, mu0, bs["pricing_draws"], bs["mean_block"]) for n in strategies}).T
    pt.to_csv(ev / "pricing_tests.csv")
    log("pricing of the 8 test portfolios by each strategy's SDF:\n" + pt[["wald", "p_chi2", "p_boot", "rms_error_ann"]].round(4).to_string())

    # training diagnostics of every refit
    diag = []
    for y in years:
        c = commons[y]
        for m in ("ei_dfl", "dfl_no_pricing"):
            for s in ctx.cfg["test_seeds"]:
                f = ctx.res / "refits" / str(y) / f"{m}_seed{s}" / "summary.json"
                sm = json.loads(f.read_text()) if f.exists() else {}
                diag.append(dict(refit=y, model=m, seed=s, gamma=c["gamma"], kappa=c["kappa"], Lb=c["Lb"],
                                 stage1_val_rnc=c["stage1_val_rnc"], best_epoch=sm.get("best_epoch"),
                                 val_utility=sm.get("validation", {}).get("utility"),
                                 two_stage_val_utility_tuned=c["two_stage_val_utility_tuned"],
                                 scale_start=sm.get("scale_start"), scale_final=sm.get("scale_final")))
    pd.DataFrame(diag).to_csv(ev / "refit_diagnostics.csv", index=False)
    return package(ctx)


def _ew(bt, t):
    s = bt.sigmas[t][0]
    return dict(w=pd.Series(1.0 / len(s), index=s), w0=0.0, prev_t=None)


def package(ctx: Ctx):
    """main_results.zip: everything needed to check the results (small files only)."""
    z = ctx.res / "main_results_tmp"
    if z.exists():
        shutil.rmtree(z)
    z.mkdir()
    for f in ["frozen_config.json"]:
        if (ctx.res / f).exists():
            shutil.copy(ctx.res / f, z / f)
    if (ctx.res / "evaluation").exists():
        shutil.copytree(ctx.res / "evaluation", z / "evaluation")
    for sub in ["tuning", "full_inputs", "refits"]:
        for f in (ctx.res / sub).rglob("*"):
            if f.is_file() and f.suffix in {".csv", ".json"} and f.name != "steps.csv" and f.stat().st_size < 5e6:
                dst = z / f.relative_to(ctx.res)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst)
    out = shutil.make_archive(str(ctx.res / "main_results"), "zip", z)
    shutil.rmtree(z)
    log(f"results: {out} ({Path(out).stat().st_size / 1e6:.1f} MB)")
    return 0


def step_status(ctx: Ctx):
    """Progress of every job: finished, running/stopped (last epoch), or not started."""
    rows = []
    def one(step, task, d, common=False):
        if common:
            st = "finished" if (d / "common.json").exists() else "not started"
            rows.append(dict(step=step, task=task, job=str(d.relative_to(ctx.res)), status=st, epoch="")); return
        if (d / "summary.json").exists():
            sm = json.loads((d / "summary.json").read_text())
            rows.append(dict(step=step, task=task, job=str(d.relative_to(ctx.res)), status="finished",
                             epoch=f"best {sm['best_epoch']} of {sm['epochs_run']}"))
        elif (d / "epochs.csv").exists():
            ep = pd.read_csv(d / "epochs.csv")
            rows.append(dict(step=step, task=task, job=str(d.relative_to(ctx.res)), status="in progress (resubmits itself)",
                             epoch=int(ep["epoch"].max())))
        else:
            rows.append(dict(step=step, task=task, job=str(d.relative_to(ctx.res)), status="not started", epoch=""))
    one("tune-common", 0, ctx.res / "tuning" / "common", common=True)
    for i, (c, sd) in enumerate(tune_jobs(ctx)):
        one("tune", i, ctx.res / "tuning" / f"{c['name']}_seed{sd}")
    rows.append(dict(step="select", task=0, job="frozen_config.json",
                     status="FROZEN" if ctx.frozen_path.exists() else "not frozen (test data locked)", epoch=""))
    rows.append(dict(step="prepare", task=0, job="full_inputs", epoch="",
                     status="finished" if (ctx.res / "full_inputs" / "prepare_done.json").exists() else "not started"))
    for i, y in enumerate(ctx.cfg["refit_years"]):
        one("refit-common", i, ctx.res / "refits" / str(y) / "common", common=True)
    for i, (y, m, sd) in enumerate(refit_jobs(ctx)):
        one("refit", i, ctx.res / "refits" / str(y) / f"{m}_seed{sd}")
    rows.append(dict(step="evaluate", task=0, job="main_results.zip", epoch="",
                     status="finished" if (ctx.res / "main_results.zip").exists() else "not started"))
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    return 0


PREREQ = {"tune-common": None, "tune": "tune-common", "select": "tune", "prepare": "select",
          "refit-common": "prepare", "refit": "refit-common", "evaluate": "refit"}


def unfinished(ctx: Ctx, step: str) -> list:
    """Task numbers of a step that have not finished (empty list = step finished)."""
    r = ctx.res
    if step == "tune-common":
        return [] if (r / "tuning" / "common" / "common.json").exists() else [0]
    if step == "tune":
        return [i for i, (c, s) in enumerate(tune_jobs(ctx)) if not (r / "tuning" / f"{c['name']}_seed{s}" / "summary.json").exists()]
    if step == "select":
        return [] if ctx.frozen_path.exists() else [0]
    if step == "prepare":
        return [] if (r / "full_inputs" / "prepare_done.json").exists() else [0]
    if step == "refit-common":
        return [i for i, y in enumerate(ctx.cfg["refit_years"]) if not (r / "refits" / str(y) / "common" / "common.json").exists()]
    if step == "refit":
        return [i for i, (y, m, s) in enumerate(refit_jobs(ctx)) if not (r / "refits" / str(y) / f"{m}_seed{s}" / "summary.json").exists()]
    if step == "evaluate":
        return [] if (r / "main_results.zip").exists() else [0]
    raise ValueError(step)


# =============================================================================== automatic driver
ORDER = ["tune-common", "tune", "select", "prepare", "refit-common", "refit", "evaluate"]


def _alog(ctx, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    with open(ctx.res / "auto_log.txt", "a") as f:
        f.write(line + "\n")


def _queued_steps():
    import subprocess
    out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"], capture_output=True, text=True).stdout
    return [n[len("safedfl-"):] for n in out.split() if n.startswith("safedfl-")]


def _tuning_ok(ctx):
    bad = []
    for c, sd in tune_jobs(ctx):
        f = ctx.res / "tuning" / f"{c['name']}_seed{sd}" / "summary.json"
        v = json.loads(f.read_text()).get("criterion") if f.exists() else None
        if v is None or not np.isfinite(v):
            bad.append(f"{c['name']}_seed{sd}")
    return bad


def step_auto(ctx: Ctx, max_hours: float = 23.0, poll_min: float = float(os.environ.get("SAFEDFL_POLL_MIN", 10)), max_tries: int = 3):
    """Runs the main pipeline from wherever it stands to the end: submits each step's unfinished tasks, waits,
    resubmits failed tasks (at most max_tries times per step), freezes the configuration by the
    pre-registered rule, and continues. Restarts itself before its own time limit."""
    import subprocess
    root = ctx.project
    state_f = ctx.res / "auto_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    t0 = time.time()
    _alog(ctx, "driver started")
    bad = data_sanity(ctx.proc / "model_panel_FULL_LOCKED.parquet")
    if bad is not None and len(bad):
        _alog(ctx, "STOPPED: the data still contain corporate-action errors (an old version of the data), e.g. "
                   + ", ".join(f"{r.symbol} {r.return_month} {r.ret_next:+.0%}" for r in bad.head(5).itertuples())
                   + ". Copy the rebuilt data into data/processed/ and start again. Nothing was run.")
        return 1
    while True:
        todo = {st: unfinished(ctx, st) for st in ORDER}
        step = next((st for st in ORDER if todo[st]), None)
        if step is None:
            _alog(ctx, "ALL DONE: results in output/main_results.zip")
            return 0
        if step == "select":
            bad = _tuning_ok(ctx)
            if bad:
                _alog(ctx, f"STOPPED: tuning results missing or invalid for {bad}; nothing frozen. See the logs in output/logs/.")
                return 1
            if ctx.cfg.get("gate") and not ctx.frozen_path.exists():
                if step_gate(ctx) != 0:
                    package(ctx)
                    _alog(ctx, "STOPPED AT GATE: Stage 2 did not beat its starting model on validation. Nothing frozen and "
                               "the 2008-2025 test data were not used. See output/main_results.zip")
                    return 0
                _alog(ctx, "validation gate passed")
            _alog(ctx, "tuning finished: freezing the configuration by the pre-registered rule")
            step_select(ctx)
            continue
        queued = _queued_steps().count(step)
        if queued == 0:
            tries = state.get(step, 0)
            if tries >= max_tries:
                _alog(ctx, f"STOPPED: step '{step}' still has unfinished tasks {todo[step]} after {tries} submissions. "
                           f"See the logs (output/logs/safedfl-{step}_*.out).")
                return 1
            tasks = ",".join(map(str, todo[step]))
            out = subprocess.run(["bash", "slurm/submit.sh", step, "--tasks", tasks], cwd=root, capture_output=True, text=True)
            state[step] = tries + 1
            state_f.write_text(json.dumps(state))
            msg = (out.stdout + out.stderr).strip().splitlines()
            _alog(ctx, f"submitted '{step}' tasks {tasks} (attempt {tries + 1}): {msg[0] if msg else ''}")
        if (time.time() - t0) / 3600 > max_hours:
            subprocess.run(["sbatch", "--job-name=safedfl-driver", "slurm/driver.sbatch"], cwd=root, capture_output=True, text=True)
            _alog(ctx, "driver time limit: a new driver job continues")
            return 0
        time.sleep(poll_min * 60)


STEPS = {"auto": step_auto, "status": step_status, "check": step_check, "tune-common": step_tune_common, "tune": step_tune,
         "gate": step_gate, "select": step_select,
         "prepare": step_prepare, "refit-common": step_refit_common, "refit": step_refit, "evaluate": step_evaluate,
         "package": package, "holdout-lock": step_holdout_lock,
         "robust-frictions": step_robust_frictions, "robust-params": step_robust_params, "robust-eval": step_robust_eval,
         "robust-ablation": step_robust_ablation, "ablation-eval": step_ablation_eval,
         "robust-fair": step_robust_fair, "fair-eval": step_fair_eval,
         "safedfl": step_robust_safedfl, "safedfl-eval": step_safedfl_eval, "safedfl-frictions": step_safedfl_frictions, "safedfl-checks": step_robust_safedfl_checks, "safedfl-checks-eval": step_safedfl_checks_eval,
         "robust-stage1": step_robust_stage1, "stage1-eval": step_stage1_eval}


def n_tasks(ctx: Ctx, step: str) -> int:
    return {"tune": len(tune_jobs(ctx)), "refit-common": len(ctx.cfg["refit_years"]), "refit": len(refit_jobs(ctx)),
            "robust-params": len(param_jobs(ctx)), "robust-ablation": len(ablation_jobs(ctx)),
            "robust-fair": len(fair_jobs(ctx)), "safedfl": len(safedfl_jobs(ctx)), "safedfl-checks": len(check_jobs(ctx)), "robust-stage1": len(s1_jobs(ctx))}.get(step, 1)


def task_list(ctx: Ctx, step: str) -> pd.DataFrame:
    if step == "tune":
        return pd.DataFrame([dict(task=i, config=c["name"], seed=s) for i, (c, s) in enumerate(tune_jobs(ctx))])
    if step == "refit":
        return pd.DataFrame([dict(task=i, year=y, model=m, seed=s) for i, (y, m, s) in enumerate(refit_jobs(ctx))])
    if step == "refit-common":
        return pd.DataFrame([dict(task=i, year=y) for i, y in enumerate(ctx.cfg["refit_years"])])
    return pd.DataFrame([dict(task=0)])
