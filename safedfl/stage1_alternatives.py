"""Comparison of Stage 1 forecasters: does the result need a neural network?
Nothing here changes the main results.

H. 'robust-stage1' (array, one task per refit year), then 'stage1-eval'.
   Only the Stage 1 forecaster is replaced; the inputs, training and validation months, gamma, costs, limits,
   fund size, optimiser and refit schedule are those of the main run. Every forecaster gives a cross-sectional
   score s_{i,t}; the expected return passed to the optimiser is
        mu_{i,t} = level + c * z_{i,t},      z = cross-sectional z-score of s over P_t,
   where level is the training-period average excess return of P_t and the scale c (monthly return per
   standard deviation) is chosen on the validation months by net utility, exactly as kappa* is chosen for the
   proposed framework. The same rule is also applied to the neural network ('mlp_zscore'), so that differences
   between forecasters are not differences in the scaling rule.
     char_composite : equal-weighted average of the ranked characteristics, each signed by its mean rank IC in
                      the training months (no fitting beyond the signs)
     mom12          : 12-month momentum rank alone
     ridge          : linear ridge regression on all Stage 1 inputs, target = rank-Gaussianised excess return,
                      penalty chosen on validation RNC
     gbm            : gradient-boosted trees (LightGBM) on the same inputs and target, early stopping on the
                      validation months
     mlp_zscore     : the main run's Stage 1 ensemble with the same z-score scaling rule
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

MODELS = ["char_composite", "mom12", "ridge", "gbm", "mlp_zscore"]
SCALES = [float(0.0005 * 2 ** (k / 2)) for k in range(17)]        # 0.05% .. 12.8% a month per cross-sectional sd
RIDGE = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]                     # penalty per observation (inputs in [-1, 1])
BURN = 12                                                          # training months rolled before validation
GBM = dict(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=2, verbose=-1)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def s1_jobs(ctx):
    return list(ctx.cfg["refit_years"])


def s1_dir(ctx, y):
    return ctx.res / "robustness" / "stage1_models" / str(y)


def s1_unfinished(ctx):
    return [i for i, y in enumerate(s1_jobs(ctx)) if not (s1_dir(ctx, y) / "done.json").exists()]


# ------------------------------------------------------------------------------ helpers
def rank_gauss_np(y: np.ndarray) -> np.ndarray:
    from scipy.special import erfinv
    r = pd.Series(y).rank(method="average").values
    return np.sqrt(2.0) * erfinv(2 * r / (len(y) + 1.0) - 1)


def zscore(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)


def stack(md, months, rows="U"):
    """Inputs and rank-Gaussianised targets of the given months (training universe U_t by default)."""
    X, Y = [], []
    for t in months:
        d = md[t]
        ok = np.isfinite(d.y)
        if ok.sum() < 10:
            continue
        X.append(d.X[ok]); Y.append(rank_gauss_np(d.y[ok]))
    return np.vstack(X).astype(np.float64), np.concatenate(Y)


def mean_ic(score_fn, md, months) -> float:
    v = []
    for t in months:
        d = md[t]
        v.append(_ic(score_fn(d.X), d.y))
    return float(np.nanmean(v))


def fit_ridge(X, Y, lam):
    n, p = X.shape
    mx, my = X.mean(0), Y.mean()
    Xc = X - mx
    b = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(p), Xc.T @ (Y - my) / n)
    return lambda Z: (np.asarray(Z, dtype=np.float64) - mx) @ b


def char_signs(md, months, idx):
    """Mean rank IC of each characteristic in the training months (its sign is used)."""
    out = np.zeros(len(idx))
    for j, c in enumerate(idx):
        out[j] = mean_ic(lambda X, c=c: X[:, c], md, months)
    return out


# ------------------------------------------------------------------------------ one refit
def step_robust_stage1(ctx, task: int):
    from .data import build_month_data, feature_columns
    from .pipeline import _refit_inputs
    from .predictor import MLP, Ensemble
    from .train import mu_dict
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    y = s1_jobs(ctx)[task]
    out = s1_dir(ctx, y)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        _log(f"Stage 1 comparison, refit {y}: already finished")
        return 0
    rec, design, panel, panel_P, bt, tp = _refit_inputs(ctx, y)
    cdir = ctx.res / "refits" / str(y) / "common"
    common = json.loads((cdir / "common.json").read_text())
    gamma = common["gamma"]
    TRAIN_ALL = list(period_months(design, "train"))
    x_cols, z_cols = feature_columns(panel)
    md, _ = build_month_data(panel, bt.sigmas, TRAIN_ALL, x_cols, z_cols)
    cols = list(x_cols) + list(z_cols)
    TRAIN = [t for t in TRAIN_ALL if t in md]
    VALID = [t for t in period_months(design, "valid") if t in md]
    TEST = [t for t in test_months(design) if t in md and t in bt.sigmas]
    burn = [t for t in TRAIN if t in bt.sigmas][-BURN:]
    need = burn + [t for t in VALID if t in bt.sigmas] + TEST
    level = float(np.mean([np.nanmean(md[t].y[md[t].P_idx]) for t in TRAIN if t in bt.sigmas]))
    _log(f"Stage 1 comparison, refit {y}: {len(TRAIN)} training, {len(VALID)} validation, {len(TEST)} test months; "
         f"gamma {gamma:.3f}; level {level:.4f} a month")

    # ---- forecasters: function X (rows of U_t) -> score
    fns, info = {}, {}
    xi = [i for i, c in enumerate(cols) if c.startswith("x_")]
    sg = char_signs(md, TRAIN, xi)
    w = np.sign(sg) / len(xi)
    fns["char_composite"] = lambda X, w=w: np.asarray(X, dtype=np.float64)[:, xi] @ w
    info["char_composite"] = dict(signs={cols[i]: float(s) for i, s in zip(xi, sg)})
    im = cols.index("x_mom12")
    fns["mom12"] = lambda X: np.asarray(X, dtype=np.float64)[:, im]
    Xtr, Ytr = stack(md, TRAIN)
    t0 = time.time()
    best = None
    for lam in RIDGE:
        f = fit_ridge(Xtr, Ytr, lam)
        v = mean_ic(f, md, VALID)
        info.setdefault("ridge", {}).setdefault("validation_ic_by_penalty", {})[str(lam)] = v
        if best is None or v > best[0]:
            best = (v, lam, f)
    fns["ridge"] = best[2]
    info["ridge"]["penalty"] = best[1]
    _log(f"  ridge: penalty {best[1]} (validation IC {best[0]:.4f}; {time.time() - t0:.0f}s)")
    try:
        import lightgbm as lgb
        Xva, Yva = stack(md, VALID)
        t0 = time.time()
        prm = dict(objective="regression", learning_rate=GBM["learning_rate"], num_leaves=GBM["num_leaves"],
                   min_data_in_leaf=GBM["min_child_samples"], bagging_fraction=GBM["subsample"],
                   bagging_freq=GBM["subsample_freq"], feature_fraction=GBM["colsample_bytree"],
                   lambda_l2=GBM["reg_lambda"], seed=GBM["random_state"], num_threads=GBM["n_jobs"],
                   deterministic=True, verbose=-1)
        g = lgb.train(prm, lgb.Dataset(Xtr, Ytr), num_boost_round=GBM["n_estimators"],
                      valid_sets=[lgb.Dataset(Xva, Yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        fns["gbm"] = lambda X, g=g: g.predict(np.asarray(X, dtype=np.float64), num_iteration=g.best_iteration)
        info["gbm"] = dict(best_iteration=int(g.best_iteration or GBM["n_estimators"]), params=prm)
        _log(f"  gbm: {info['gbm']['best_iteration']} trees ({time.time() - t0:.0f}s)")
    except ImportError:
        info["gbm"] = dict(skipped="lightgbm is not installed")
        _log("  gbm: SKIPPED (lightgbm is not installed)")
    model = Ensemble([MLP(common["n_in"]) for _ in ctx.cfg["stage1"]["seeds"]])
    model.load_state_dict(torch.load(cdir / "stage1_ensemble.pt"))
    nn_mu = mu_dict(model, md, need)

    # ---- scale on validation, forecasts for validation + test
    choices = []
    for name in MODELS:
        if name not in fns and name != "mlp_zscore":
            continue
        sub = out / name
        if (sub / "mu.pkl").exists():
            choices.append(json.loads((sub / "choice.json").read_text()))
            continue
        sub.mkdir(exist_ok=True)
        if name == "mlp_zscore":
            sc = {t: np.asarray(nn_mu[t], dtype=np.float64) for t in need}
        else:
            sc = {t: fns[name](md[t].X[md[t].P_idx]) for t in need}
        z = {t: zscore(sc[t]) for t in need}
        vm = [t for t in VALID if t in bt.sigmas]
        s0 = bt.sigmas[burn[0]][0]
        start = dict(w=pd.Series(1.0 / len(s0), index=s0), w0=0.0, prev_t=None)
        rows = []
        for c in SCALES:
            mu = {t: level + c * z[t] for t in burn + vm}
            p, _ = bt.run(mu, gamma, burn + vm, start=start)
            r = p.loc[vm, "r_net"].values
            rows.append(dict(scale=c, val_utility=float(r.mean() - 0.5 * gamma * r.var()),
                             val_sharpe=float(np.sqrt(12) * r.mean() / r.std()), val_turnover=float(p.loc[vm, "turnover"].mean())))
        grid = pd.DataFrame(rows)
        grid.to_csv(sub / "grid.csv", index=False)
        b = grid.loc[grid["val_utility"].idxmax()]
        c = float(b["scale"])
        pickle.dump({str(t): level + c * z[t] for t in vm + TEST}, open(sub / "mu.pkl", "wb"))
        ch = dict(model=name, refit=y, scale=c, at_edge=bool(c in (SCALES[0], SCALES[-1])),
                  val_utility=float(b["val_utility"]), val_sharpe=float(b["val_sharpe"]),
                  burn_ic=float(np.nanmean([_ic(sc[t], md[t].y[md[t].P_idx]) for t in burn])),
                  val_ic=float(np.nanmean([_ic(sc[t], md[t].y[md[t].P_idx]) for t in vm])),
                  two_stage_val_utility_tuned=common["two_stage_val_utility_tuned"], level=level)
        (sub / "choice.json").write_text(json.dumps(ch, indent=1))
        choices.append(ch)
        _log(f"  {name}: scale {c:.4f} per sd (validation utility {ch['val_utility']:.5f}, Sharpe {ch['val_sharpe']:.2f}, "
             f"IC {ch['val_ic']:.3f}){'  AT GRID EDGE' if ch['at_edge'] else ''}")
    (out / "models.json").write_text(json.dumps(info, indent=1, default=str))
    pd.DataFrame(choices).to_csv(out / "choices.csv", index=False)
    (out / "done.json").write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M"))))
    return 0


# ------------------------------------------------------------------------------ evaluation
def step_stage1_eval(ctx):
    from .scaling_rules import diagnostics
    from .pipeline import load_inputs
    require_frozen(ctx.frozen_path, ctx.dev_panel)
    todo = s1_unfinished(ctx)
    if todo:
        _log(f"{len(todo)} Stage 1 comparison refits are not finished: tasks {todo}")
        return 2
    rob = ctx.res / "robustness"
    out = rob / "stage1_models"
    panel, panel_P, bt, tp = load_inputs(ctx, "full")
    years, designs, commons, warm, test, owner, gamma = setup(ctx, bt)
    g_ret = pd.Series({t + 1: gamma[t] for t in test})
    g_build = {t: gamma[t] for t in warm + test}
    bs = ctx.cfg["bootstrap"]
    main = pd.read_csv(ctx.res / "evaluation" / "monthly_net_excess_returns.csv", index_col=0)
    main.index = pd.PeriodIndex(main.index.astype(str), freq="M")
    models = [m for m in MODELS if all((s1_dir(ctx, y) / m / "mu.pkl").exists() for y in years)]
    paths, mus = {}, {}
    for m in models:
        mus[m] = {y: pickle.load(open(s1_dir(ctx, y) / m / "mu.pkl", "rb")) for y in years}
        paths[m] = run_path(bt, mus[m], owner, g_build, warm, test)
        paths[m].to_csv(out / f"path_{m}.csv")
        _log(f"{m}: test path done")
    for n in ("s_pto", "pto", "ei_dfl"):
        f = ctx.res / "evaluation" / f"path_{n}.csv"
        if f.exists():
            p = pd.read_csv(f, index_col=0)
            p.index = pd.PeriodIndex(p.index.astype(str), freq="M")
            paths[n] = p
    R = pd.DataFrame({m: paths[m]["r_net"] for m in models})
    for n in ("s_pto", "pto", "ei_dfl", "market_ew", "market_tvw"):
        R[n] = main[n]
    R.to_csv(out / "stage1_returns.csv")
    tab = summarise(R[models + ["s_pto", "pto", "market_ew"]], paths, g_ret, bs)
    tab["corr_with_s_pto"] = tab["strategy"].map(lambda n: float(R[n].corr(R["s_pto"])))
    tab.to_csv(out / "stage1_summary.csv", index=False)
    for _, r in tab.iterrows():
        _log(f"{r['strategy']}: Sharpe {r['sharpe']:.3f}")

    rows = []
    for y in years:
        win = [t + 1 for t in test_months(designs[y]) if t + 1 in R.index]
        for n in R:
            x = R.loc[win, n]
            rows.append(dict(refit=y, strategy=n, mean_ann=12 * x.mean(), sharpe=float(np.sqrt(12) * x.mean() / x.std())))
    pd.DataFrame(rows).to_csv(out / "stage1_by_refit.csv", index=False)

    ic_rows = []
    for t in test:
        y = owner[t]
        ex = bt.P[t].loc[list(bt.sigmas[t][0]), "exret_next"].values.astype(float)
        ic_rows.append(dict(month=str(t), refit=y, **{m: _ic(mus[m][y][str(t)], ex) for m in models}))
    ic = pd.DataFrame(ic_rows)
    ic.to_csv(out / "stage1_monthly_ic.csv", index=False)
    s = ic.drop(columns="month").groupby("refit").mean()
    s.loc["all"] = ic.drop(columns=["month", "refit"]).mean()
    s.to_csv(out / "stage1_ic_summary.csv")
    pd.concat([pd.read_csv(s1_dir(ctx, y) / "choices.csv") for y in years]).to_csv(out / "stage1_choices.csv", index=False)
    diagnostics(ctx, R, paths, out / "diagnostics")

    z = rob.parent / "stage1_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.glob("*.csv")) + sorted((out / "diagnostics").glob("*.csv")):
            f.write(p, p.relative_to(rob.parent))
        for y in years:
            for p in [s1_dir(ctx, y) / "models.json"] + sorted(s1_dir(ctx, y).glob("*/grid.csv")):
                if p.exists():
                    f.write(p, p.relative_to(rob.parent))
    _log(f"Stage 1 model comparison finished; {z} written")
    return 0
