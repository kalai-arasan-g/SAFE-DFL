"""SAFE-DFL command line: runs every step of the study.  Usage:
    python run.py <step> [--task N] [--project DIR] [--config FILE] [--budget MINUTES]
Steps: status, check, tune-common, tune, select, prepare, refit-common, refit, evaluate, package, tasks, ntasks --of STEP.
--task defaults to $SLURM_ARRAY_TASK_ID (job arrays). Exit code 3 = stopped at the time budget; run again to resume."""
import argparse
import os
import warnings

# CVXPY warns when Clarabel stops slightly short of full accuracy; the layer re-solves and polishes
# those solutions itself, so the warning only floods the logs.
warnings.filterwarnings("ignore", message="Solution may be inaccurate")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from safedfl import pipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=list(pipeline.STEPS) + ["tasks", "ntasks", "todo"])
ap.add_argument("--of", default=None, help="with ntasks: the step whose number of array tasks to print")
ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
ap.add_argument("--project", default=str(HERE.parent))
ap.add_argument("--config", default=None)
ap.add_argument("--preview", action="store_true", help="with select: show the choice without freezing")
ap.add_argument("--budget", type=float, default=None, help="minutes before stopping to checkpoint")
a = ap.parse_args()
ctx = pipeline.Ctx(Path(a.project), Path(a.config) if a.config else None)
ctx.preview = a.preview
if a.budget:
    ctx.cfg["time_budget_min"] = a.budget
if a.step == "todo":
    t = pipeline.unfinished(ctx, a.of); print(",".join(map(str, t)) if t else "none"); sys.exit(0)
if a.step == "ntasks":
    print(pipeline.n_tasks(ctx, a.of)); sys.exit(0)
if a.step == "tasks":
    for st in ("tune", "refit-common", "refit"):
        print(f"{st}: {pipeline.n_tasks(ctx, st)} tasks"); print(pipeline.task_list(ctx, st).to_string(index=False))
    sys.exit(0)
fn = pipeline.STEPS[a.step]
code = fn(ctx, a.task) if a.step in ("tune", "refit-common", "refit", "robust-params", "robust-ablation", "robust-fair", "safedfl", "robust-stage1", "safedfl-checks") else fn(ctx)
sys.exit(code or 0)
