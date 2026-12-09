"""Deflated Sharpe ratio of SAFE-DFL (Bailey and Lopez de Prado, 2014), as in Section 4.10 of the paper.

It collects the monthly net excess returns of every configuration that has test-period results, from the
output folder of the pipeline, and computes

    SR0 = sqrt(V) [ (1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)) ],      g = Euler-Mascheroni constant
    DSR = Phi( (SR - SR0) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1) / 4 SR^2) ),

with Sharpe ratios in monthly units, V the variance of the test Sharpe ratios of all trials, N the number of
trials (the test trials plus the preliminary variants examined during development) and skew and kurt
(not excess) of the monthly returns of the chosen strategy.

Usage:
    python paper/deflated_sharpe.py --paper               # from the result files in paper/results/
    python paper/deflated_sharpe.py                       # after a full run: reads output/, N = trials found + 5
    python paper/deflated_sharpe.py --output DIR --extra 5 --strategy safe_dfl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def _read(f: Path) -> pd.DataFrame:
    d = pd.read_csv(f, index_col=0)
    d.index = d.index.astype(str)
    return d


def collect_trials(out: Path) -> pd.DataFrame:
    """Monthly net excess returns (columns) of every configuration with test results."""
    rob = out / "robustness"
    cols = {}
    main = _read(out / "evaluation" / "monthly_net_excess_returns.csv")
    for n in ("ei_dfl", "dfl_no_pricing", "s_pto", "pto"):
        cols[n] = main[n]
    fair = _read(rob / "fair_returns.csv")
    for n in ("grid_kappa_level", "grid_kappa_only", "ic_scale", "topn_buffer"):
        cols[n] = fair[n]
    for f in sorted(rob.glob("ablation_returns_*.csv")):
        cols["abl_" + f.stem[len("ablation_returns_"):]] = _read(f)["ablation"]
    for f in sorted(rob.glob("params_returns_*.csv")):
        cols["par_" + f.stem[len("params_returns_"):]] = _read(f)["ei_dfl"]
    s1 = _read(rob / "stage1_models" / "stage1_returns.csv")
    for n in ("char_composite", "mom12", "ridge", "gbm", "mlp_zscore"):
        cols["s1_" + n] = s1[n]
    sd = _read(rob / "safe_dfl" / "safedfl_returns.csv")
    for n in ("safe_dfl", "d_e2e"):
        cols[n] = sd[n]
    chk = _read(rob / "safedfl_checks" / "checks_returns.csv")
    for n in [c for c in chk.columns if c.startswith("chk_")]:
        cols[n] = chk[n]
    return pd.DataFrame(cols)


def deflated_sharpe(r: pd.Series, trial_sr_monthly: np.ndarray, n_trials: int) -> dict:
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    V = np.var(trial_sr_monthly, ddof=1)
    sr0 = np.sqrt(V) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                        + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    psr = stats.norm.cdf(sr * np.sqrt(T - 1) / denom)
    dsr = stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)
    return dict(months=T, sharpe_ann=sr * np.sqrt(12), skew=skew, kurtosis=kurt, n_trials=n_trials,
                sr0_ann=sr0 * np.sqrt(12), psr=psr, dsr=dsr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "output"))
    ap.add_argument("--strategy", default="safe_dfl")
    ap.add_argument("--extra", type=int, default=5, help="preliminary variants examined before the test results")
    ap.add_argument("--paper", action="store_true", help="use the result files in paper/results/")
    a = ap.parse_args()
    if a.paper:
        res_dir = Path(__file__).resolve().parent / "results"
        r = pd.read_csv(res_dir / "monthly_net_excess_returns.csv", index_col=0)[a.strategy]
        sr_ann = pd.read_csv(res_dir / "dsr_trial_sharpe_ratios.csv", index_col=0)["sharpe_ann"]
        print(f"{len(sr_ann)} trials with test results; annual Sharpe ratios from {sr_ann.min():.3f} to {sr_ann.max():.3f}")
        for n in (len(sr_ann) + a.extra, 100):
            res = deflated_sharpe(r, sr_ann.values / np.sqrt(12), n)
            print(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()))
        return
    R = collect_trials(Path(a.output))
    sr = R.mean() / R.std()
    print(f"{R.shape[1]} trials with test results; annual Sharpe ratios from {np.sqrt(12) * sr.min():.3f} "
          f"to {np.sqrt(12) * sr.max():.3f}")
    for n in (R.shape[1] + a.extra, 100):
        res = deflated_sharpe(R[a.strategy], sr.values, n)
        print(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()))
    (np.sqrt(12) * sr).rename("sharpe_ann").to_csv(Path(a.output) / "dsr_trials.csv")


if __name__ == "__main__":
    main()
