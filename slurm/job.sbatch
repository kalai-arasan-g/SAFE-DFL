#!/bin/bash
# One SAFE-DFL pipeline step as a Slurm job (or one task of a job array).
# Do not call directly; use:  bash slurm/submit.sh <step>
#SBATCH --job-name=safedfl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=output/logs/%x_%A_%a.out
# ---- site-specific lines: uncomment and edit if your cluster needs them --------------------------
##SBATCH --partition=cpu
##SBATCH --account=YOUR_PROJECT_ACCOUNT
# module load python/3.11
# ---------------------------------------------------------------------------------------------------
STEP="$1"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
if [ -f env/venv/bin/activate ]; then source env/venv/bin/activate; fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
# Stop and save a checkpoint 45 minutes before the time limit (BUDGET is set by submit.sh from --time).
BUDGET="${SAFEDFL_BUDGET:-1395}"
echo "step=$STEP task=${SLURM_ARRAY_TASK_ID:-0} node=$(hostname) start=$(date)"
python -u run.py "$STEP" --budget "$BUDGET"
CODE=$?
echo "exit code $CODE at $(date)"
if [ "$CODE" -eq 3 ]; then
  echo "time budget reached: resubmitting this task to continue from its checkpoint"
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    sbatch --array="$SLURM_ARRAY_TASK_ID" --job-name="$SLURM_JOB_NAME" --mem="${SLURM_MEM_PER_NODE:-24576}M" \
      --time="${SAFEDFL_TIME:-24:00:00}" --export=ALL "$ROOT/slurm/job.sbatch" "$STEP"
  else
    sbatch --job-name="$SLURM_JOB_NAME" --mem="${SLURM_MEM_PER_NODE:-24576}M" --time="${SAFEDFL_TIME:-24:00:00}" \
      --export=ALL "$ROOT/slurm/job.sbatch" "$STEP"
  fi
fi
exit $CODE
