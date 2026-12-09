#!/bin/bash
# Submit one pipeline step as a Slurm job (or job array). Run from anywhere:
#     bash slurm/submit.sh <step> [--after JOBID] [--tasks 1,3,5]
# --after JOBID : start only when job JOBID has finished successfully
# --tasks LIST  : submit only these array tasks (for example to re-run a failed task)
# Submit a step only after the step before it has finished (python run.py status).
set -e
cd "$(dirname "$0")/.."
STEP="$1"; shift || true
DEP=""; TASKS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --after) DEP="--dependency=afterok:$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -f env/venv/bin/activate ] && source env/venv/bin/activate
mkdir -p output/logs
N=$(python run.py ntasks --of "$STEP")
case "$STEP" in
  prepare)                                      MEM=64G; TIME=12:00:00 ;;
  tune-common|refit-common|evaluate|*-eval)     MEM=32G; TIME=24:00:00 ;;
  check|status|select|gate|package)             MEM=8G;  TIME=01:00:00 ;;
  *)                                            MEM=24G; TIME=24:00:00 ;;
esac
H=${TIME%%:*}; M=$(echo "$TIME" | cut -d: -f2)
export SAFEDFL_BUDGET=$(( 10#$H * 60 + 10#$M - 45 )) SAFEDFL_TIME="$TIME"
ARR=""
if [ "$N" -gt 1 ]; then
  if [ -n "$TASKS" ]; then ARR="--array=$TASKS"; else ARR="--array=0-$((N-1))"; fi
fi
sbatch $ARR $DEP --job-name="safedfl-$STEP" --mem="$MEM" --time="$TIME" --export=ALL slurm/job.sbatch "$STEP"
echo "submitted $STEP ($N task(s), $MEM, $TIME). Watch: squeue -u \$USER ; logs in output/logs/"
