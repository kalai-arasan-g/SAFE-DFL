#!/bin/bash
# Runs the main pipeline (tune-common -> tune -> select -> prepare -> refit-common -> refit -> evaluate)
# from wherever it stands, submitting the worker jobs and waiting for them:
#     sbatch slurm/driver.sbatch
#SBATCH --job-name=safedfl-driver
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --output=output/logs/driver_%j.out
##SBATCH --partition=cpu
##SBATCH --account=YOUR_PROJECT_ACCOUNT
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
if [ -f env/venv/bin/activate ]; then source env/venv/bin/activate; fi
python -u run.py auto
