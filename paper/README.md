# Paper: results, tables and figures

## Files in this folder

| File | Content |
|---|---|
| `results/monthly_net_excess_returns.csv` | monthly net excess returns, January 2008 to December 2025, of SAFE-DFL, D-E2E, S-PTO, PTO, EI-DFL, DFL without pricing and the two market portfolios (EW, TVW), as reported in the paper |
| `results/dsr_trial_sharpe_ratios.csv` | annualised test Sharpe ratios of the 41 configurations counted in the deflated Sharpe ratio |
| `deflated_sharpe.py` | deflated Sharpe ratio (Section 4.10). `python paper/deflated_sharpe.py --paper` reproduces the values in the paper from the two files above; without `--paper` it reads a full run from `output/` |
| `figures/fig1_framework.tex`, `figures/fig2_architecture.tex` | TikZ sources of Figures 1 and 2 (compile with `pdflatex`; they use `preamble.tex` and the `*_body.tex` files) |
| `figures/fig4_diagnostics.py` | Figure 4 (diagnostics of SAFE-DFL) from the outputs of a full run |

## Where each table and figure comes from (after a full run, all paths under `output/`)

| Paper | Output files |
|---|---|
| Table 1 (sample) | `output/step2_fix_report/coverage_audit.csv` and the panels of notebooks 03–04 |
| Table 4 (performance) | `robustness/safe_dfl/safedfl_summary.csv`; EW and TVW turnover and cost from `robustness/safedfl_frictions/benchmark_turnover_cost.csv` |
| Figure 3 (cumulative wealth) | cumulative product of `robustness/safe_dfl/safedfl_returns.csv` |
| Table 5 (alphas on the market) and Table 7 (IIMA factors) | `robustness/safe_dfl/diagnostics/alphas_and_portfolio_stats.csv` |
| Table 6 (paired tests) | `robustness/safe_dfl/safedfl_summary.csv` (columns `vs_*`) and `robustness/safedfl_checks/checks_summary.csv` |
| Table 8 (sub-periods) | sub-period means and Sharpe ratios of `robustness/safe_dfl/safedfl_returns.csv` |
| Table 9 (refit windows) | `robustness/safe_dfl/safedfl_by_refit.csv`, `robustness/safe_dfl/safedfl_training.csv`, `refits/<year>/common/common.json` |
| Table 10 (scaling rules) | `robustness/fair_summary.csv` |
| Table 11 (Stage 1 forecasters) | `robustness/stage1_models/stage1_summary.csv`, `stage1_ic_summary.csv` |
| Table 12 (checks of SAFE-DFL) | `robustness/safedfl_checks/checks_summary.csv` |
| Table 13 (forecast accuracy) | `robustness/forecast_accuracy/*.csv`, `robustness/safe_dfl/safedfl_ic_summary.csv` |
| Table 14 (frictions) | `robustness/safedfl_frictions/summary.csv` |
| Online Appendix Table OA.1 (EI-DFL ablations) | `robustness/ablation_summary.csv` |
| Online Appendix Table OA.2 (EI-DFL settings) | `robustness/params_summary.csv` |
| Figure 4 | `python paper/figures/fig4_diagnostics.py output/robustness/safe_dfl/safedfl_returns.csv output/robustness/fair_summary.csv output/robustness/safe_dfl/safedfl_monthly_ic.csv output/robustness/safe_dfl/diagnostics/rolling_beta_36m.csv` |
| Deflated Sharpe ratio | `python paper/deflated_sharpe.py` |

Table numbers follow the order of the tables in the submitted manuscript and may change in the published version.
