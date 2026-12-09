#!/bin/bash
# One-time set-up of the Python environment (on a cluster: run on a login node), from the repository folder:
#     bash env/setup_env.sh
# If your cluster uses environment modules, load a Python 3.10+ module first (for example: module load python/3.11).
# With conda instead:  conda create -n safedfl python=3.10 && conda activate safedfl, then run the pip lines below.
set -e
cd "$(dirname "$0")/.."
python3 -m venv env/venv
source env/venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "import torch, cvxpy, clarabel, pandas; print('ok: torch', torch.__version__, '| cvxpy', cvxpy.__version__, '| pandas', pandas.__version__)"
echo "Environment ready in env/venv. The Slurm jobs activate it automatically."
