# SAFE-DFL: cost-aware end-to-end learning for machine learning portfolios

Code for the paper **"Cost-aware end-to-end learning for machine learning portfolios: Evidence from Indian
equities"** (submitted to the *International Review of Financial Analysis*).

SAFE-DFL (**S**caled, **A**nchored and **F**ine-tuned **E**nd-to-end **D**ecision-**F**ocused **L**earning) turns
machine learning forecasts of stock returns into a portfolio that can be traded after realistic costs. It has
three steps, all re-estimated every three years:

1. **Forecast.** An ensemble of five small feed-forward networks forecasts next-month excess returns from 14
   stock characteristics and four macroeconomic states (loss: rank correlation plus a Huber term).
2. **Scale and optimise.** The spread of the forecasts is rescaled by one factor κ*, chosen on 24 validation
   months for the net utility of the portfolio, and a convex portfolio problem turns them into weights. The
   problem has stock-level spreads, dated Indian statutory charges, square-root market impact and position,
   sector, liquidity and cash limits.
3. **Fine-tune.** All network weights and κ are trained again through the same portfolio problem, with exact
   gradients through the sequence of portfolios. The loss combines the net utility of the portfolio path with a
   forecast-fit term, whose weight is set by gradient norms. Early stopping on the validation months keeps the
   Step 2 network when fine-tuning does not help.

Data: the 200 most liquid stocks of the National Stock Exchange of India (NSE), test period January 2008 to
December 2025, free public data only.

## Names in the paper and in the code

| Paper | Code (strategy name in output files) | Where |
|---|---|---|
| SAFE-DFL (proposed) | `safe_dfl` | `safedfl/finetune.py`, `safedfl/train.py` |
| S-PTO: scaled predict-then-optimise (Steps 1–2) | `s_pto` | `safedfl/pipeline.py` |
| PTO: raw forecasts, κ = 1 | `pto` | `safedfl/pipeline.py` |
| D-E2E: fine-tuning with the decision loss only | `d_e2e` | `safedfl/finetune.py` |
| EI-DFL: learned calibration with Euler penalty | `ei_dfl` | `safedfl/ei_dfl.py` |
| DFL without pricing (EI-DFL with λ_E = 0) | `dfl_no_pricing` | `safedfl/ei_dfl.py` |
| EW and TVW market portfolios of the top 200 | `market_ew`, `market_tvw` | `safedfl/testports.py` |
| Alternative scaling rules (long-window grid, IC rule, top-50 rule) | `grid_kappa_only`, `grid_kappa_level`, `ic_scale`, `topn_buffer` | `safedfl/scaling_rules.py` |
| Alternative Stage 1 forecasters | `char_composite`, `mom12`, `ridge`, `gbm`, `mlp_zscore` | `safedfl/stage1_alternatives.py` |
| Checks of SAFE-DFL (seeds, settings, ablations) | `chk_*` | `safedfl/finetune.py` |

## Repository layout

```
SAFE-DFL/
├── README.md                this file
├── run.py                   command line for every step of the model pipeline
├── config/config.json       all settings (fixed on development data, to December 2007)
├── safedfl_data/            data construction: bhavcopy, corporate actions, exits, panel, characteristics, macro
├── safedfl/                 model, portfolio layer, training, evaluation
│   ├── predictor.py, losses.py, train.py    Step 1 network and the end-to-end trainer
│   ├── layer.py, backtest.py                differentiable portfolio problem and the monthly path
│   ├── costs.py, risk.py, prepare.py        trading costs and factor risk model
│   ├── pipeline.py                          main steps (tuning, freeze, refits, evaluation of S-PTO, PTO, EI-DFL)
│   ├── finetune.py                          Step 3: SAFE-DFL, D-E2E, frictions and checks
│   ├── ei_dfl.py                            EI-DFL benchmark
│   ├── scaling_rules.py, stage1_alternatives.py, robust.py   comparisons and robustness checks
│   └── evaluate.py, testports.py, schedule.py, data.py       statistics, test portfolios, refit schedule
├── tests/                   113 tests on synthetic data (no real data needed)
├── notebooks/               data build, notebooks 01 to 05
├── slurm/                   job scripts for a Slurm cluster
├── env/setup_env.sh         one-time Python environment set-up
├── data/                    empty; filled by the notebooks (see data/README.md)
└── paper/                   result files, deflated Sharpe ratio, figure sources (see paper/README.md)
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/[github-user]/SAFE-DFL.git
cd SAFE-DFL
bash env/setup_env.sh            # creates env/venv with PyTorch (CPU), CVXPY, Clarabel, pandas, ...
source env/venv/bin/activate
python -m pytest -q tests        # about 3 minutes; all tests should pass
```

The versions used for the paper are listed in `requirements.txt`.

## Reproducing the paper

### 1. Build the data (notebooks 01 to 05)

Run the notebooks in `notebooks/` in order. They download the NSE, FRED and IIMA files and write the model inputs
to `data/processed/`. They were run on Google Colab with the repository on Google Drive; set `PROJECT` in the
first cell to your own copy. See `data/README.md` for the sources and the list of files.

### 2. Run the model pipeline

Check the data and the environment first:

```bash
python run.py check
```

**Main run** (Step 1, Step 2, the S-PTO, PTO and EI-DFL portfolios): either start the driver, which submits every
step and waits for it,

```bash
sbatch slurm/driver.sbatch
```

or submit the steps one by one, each after the previous one has finished (`python run.py status`):

```bash
bash slurm/submit.sh tune-common
bash slurm/submit.sh tune
python run.py select           # freezes the configuration; the test data are locked until this is done
bash slurm/submit.sh prepare
bash slurm/submit.sh refit-common
bash slurm/submit.sh refit
bash slurm/submit.sh evaluate
```

**SAFE-DFL and the comparisons** (each array step first, then its evaluation step):

| Steps | Gives |
|---|---|
| `safedfl` → `safedfl-eval` | SAFE-DFL and D-E2E (Tables 4–9, 13) |
| `safedfl-frictions` | trading frictions and fund size (Table 14) |
| `safedfl-checks` → `safedfl-checks-eval` | seeds, settings and ablations of Step 3 (Table 12) |
| `robust-fair` → `fair-eval` | alternative scaling rules (Table 10) |
| `robust-stage1` → `stage1-eval` | alternative Stage 1 forecasters (Table 11) |
| `robust-frictions` | forecast accuracy (Table 13) |
| `robust-ablation` → `ablation-eval` | EI-DFL ablations (Online Appendix, Table OA.1) |
| `robust-params` → `robust-eval` | EI-DFL settings (Online Appendix, Table OA.2) |

for example `bash slurm/submit.sh safedfl`, then `bash slurm/submit.sh safedfl-eval`. Finally

```bash
python paper/deflated_sharpe.py
```

All outputs go to `output/`. `paper/README.md` lists which output file gives which table.

**Without Slurm.** Every step also runs directly: `python run.py <step> --task N` for task N of an array step
(`python run.py ntasks --of <step>` gives the number of tasks). A step that reaches its time budget stops with
exit code 3 after saving a checkpoint; running it again continues from there.

**Site settings.** If your cluster needs a partition, account or module line, edit the marked lines at the top of
`slurm/job.sbatch` and `slurm/driver.sbatch`.

### Computing resources

The runs for the paper used a Slurm cluster with AMD EPYC 9354 processors and no GPU. Each job used 2 CPU cores and
24–32 GB of requested memory (64 GB for `prepare`); the peak memory actually used was about 7.5 GB. The final set
of runs took 484 jobs and about 384 job-hours; one Step 3 fine-tuning run (one refit) took 1.7 hours on average.

### Checking the reported numbers without a full run

`paper/results/` holds the monthly net excess returns of the main strategies and the test Sharpe ratios of all 41
configurations. For example,

```bash
python paper/deflated_sharpe.py --paper
```

gives the deflated Sharpe ratio of SAFE-DFL reported in the paper (0.918 with 46 trials).

## Notes

- All random seeds are fixed. Small numerical differences across machines and library versions are possible,
  because the portfolio problem is solved numerically.
- The NSE sector labels are current labels applied to past years (see the limitations in the paper).
- Code comments sometimes refer to sections of the methodology; the section numbers of the paper may differ.

## Citation

See `CITATION.cff`. If you use this code, please cite the paper.

## License

MIT (see `LICENSE`). The data are not covered by this license; they remain subject to the terms of their sources.
