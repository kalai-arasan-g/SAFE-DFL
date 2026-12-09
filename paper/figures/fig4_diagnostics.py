"""Figure 4: diagnostics of SAFE-DFL (S-PTO + end-to-end fine-tuning), 2008-2025.

Inputs (paths given on the command line):
  safedfl_returns.csv          monthly net excess returns (robustness/safe_dfl/safedfl_returns.csv); columns safe_dfl, s_pto, market_ew, ...
  fair_summary.csv         full-period summary of the scaling rules (robustness/fair_summary.csv)
  safedfl_monthly_ic.csv       monthly rank IC of the fine-tuned forecasts (robustness/safe_dfl/safedfl_monthly_ic.csv)
  rolling_beta_36m.csv     36-month rolling betas (robustness/safe_dfl/diagnostics/rolling_beta_36m.csv)
Usage: python fig4_diagnostics.py safedfl_returns.csv fair_summary.csv safedfl_monthly_ic.csv rolling_beta_36m.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400})
BLUE, MID, ORANGE, AQUA, GREY, LIGHT = "#257de0", "#5b9be6", "#f47230", "#00b894", "#8c8c8c", "#9cc4f0"

f_ret, f_fs, f_ic, f_beta = sys.argv[1:5]
R = pd.read_csv(f_ret, index_col=0); R.index = pd.PeriodIndex(R.index, freq="M")
fs = pd.read_csv(f_fs).set_index("strategy")
ic = pd.read_csv(f_ic); ic["month"] = pd.PeriodIndex(ic["month"], freq="M"); ic = ic.set_index("month")["safe_dfl"]
beta = pd.read_csv(f_beta, index_col=0); beta.index = pd.PeriodIndex(beta.index, freq="M")

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
# (a) proposed vs two-stage, monthly
a = ax[0, 0]
x, y = 100 * R["s_pto"], 100 * R["safe_dfl"]
per = np.where(R.index.year <= 2013, 0, np.where(R.index.year <= 2019, 1, 2))
for k, (lab, c, m) in enumerate([("2008–2013", BLUE, "o"), ("2014–2019", ORANGE, "s"), ("2020–2025", AQUA, "^")]):
    s = per == k
    a.scatter(x[s], y[s], s=12, color=c, marker=m, alpha=0.8, linewidths=0, label=lab)
lim = [-30, 22]
a.plot(lim, lim, ls="--", color=GREY, lw=0.8); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("S-PTO, % per month"); a.set_ylabel("SAFE-DFL, % per month")
a.set_title("Fine-tuning shifts returns only a little")
a.text(0.97, 0.05, f"correlation {np.corrcoef(x, y)[0, 1]:.2f}", transform=a.transAxes, ha="right", fontsize=7, color="#555555")
a.legend(loc="upper left", handletextpad=0.2)
# (b) Sharpe ratio by rule
a = ax[0, 1]
safedfl_sr = np.sqrt(12) * R["safe_dfl"].mean() / R["safe_dfl"].std()
rules = [("pto", "PTO: raw forecasts (κ = 1)"), ("topn_buffer", "Top-50 rule, no optimiser"),
         ("grid_kappa_level", "κ and level, long window"), ("ic_scale", "IC scale (Grinold–Kahn)"),
         ("ei_dfl", "EI-DFL (learned calibration)"), ("grid_kappa_only", "κ only, long window"),
         ("s_pto", "S-PTO: κ* on validation"), ("safe_dfl", "SAFE-DFL: κ* + fine-tuning")]
vals = [safedfl_sr if k == "safe_dfl" else fs.loc[k, "sharpe"] for k, _ in rules]
cols = [GREY if k == "pto" else ORANGE if k == "ei_dfl" else BLUE if k == "safe_dfl" else MID if k == "s_pto" else LIGHT
        for k, _ in rules]
yy = np.arange(len(rules))
a.barh(yy, vals, color=cols, height=0.62)
for i, v in enumerate(vals):
    a.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=7)
a.set_yticks(yy, [lab for _, lab in rules]); a.set_xlim(0, 0.6); a.set_ylim(-0.6, len(rules) - 0.1)
ew = fs.loc["market_ew", "sharpe"]
a.axvline(ew, color=GREY, ls=":", lw=0.9); a.text(ew + 0.006, len(rules) - 0.45, "EW market", fontsize=7, color="#555555")
a.set_xlabel("Sharpe ratio, 2008–2025"); a.set_title("Scaling gives most of the gain")
# (c) monthly rank IC of the proposed forecasts
a = ax[1, 0]
xi = ic.index.to_timestamp()
a.bar(xi, ic.values, width=25, color=LIGHT, label="monthly rank IC")
a.plot(xi, ic.rolling(12).mean().values, color=BLUE, lw=1.4, label="12-month average")
a.axhline(0, color=GREY, lw=0.6); a.set_ylabel("Rank IC"); a.set_ylim(-0.7, 0.95); a.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
a.set_title("Forecast skill is positive but weaker after 2019")
a.set_xticks(pd.to_datetime(["2008-01-01", "2012-01-01", "2016-01-01", "2020-01-01", "2024-01-01"]), ["2008", "2012", "2016", "2020", "2024"])
a.legend(loc="upper right", handlelength=1.4)
# (d) rolling beta
a = ax[1, 1]
xb = beta.index.to_timestamp()
a.plot(xb, beta["safe_dfl"], color=BLUE, lw=1.4, label="SAFE-DFL")
a.plot(xb, beta["s_pto"], color=MID, lw=1.0, ls="--", label="S-PTO")
a.plot(xb, beta["market_ew"], color=GREY, lw=1.0, ls=":", label="EW market")
a.axhline(1, color=GREY, lw=0.5); a.set_ylabel("Market beta (IIMA), 36 months")
a.set_title("Beta mostly below the EW market's")
a.set_xticks(pd.to_datetime(["2012-01-01", "2016-01-01", "2020-01-01", "2024-01-01"]), ["2012", "2016", "2020", "2024"])
a.legend(loc="upper right")
for a_, l, dx in zip(ax.flat, "abcd", (-0.16, -0.62, -0.16, -0.16)):
    a_.text(dx, 1.02, l, transform=a_.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.tight_layout(w_pad=1.2, h_pad=1.4)
fig.savefig(Path(__file__).with_name("fig4_diagnostics.pdf"))
