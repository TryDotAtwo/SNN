#!/usr/bin/env bash
# Run after the primary inference jobs. No concurrent GPU runs.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1"
workers=$2
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
for fold in 0 1 2; do
  for arm in joint acute cut; do
    if [ ! -s "cue/$fold/$arm-counts.npz" ]; then
      python3 -u "$here/delayed_eval.py" study cue --folds "$fold" --arms "$arm"
    fi
    if [ ! -s "cue/$fold/$arm-early.npz" ]; then
      python3 -u "$here/retention.py" collect cue --folds "$fold" --arms "$arm"
    fi
    (
     if [[ -n ${PROBE_BLAS:-} ]]; then
        export LD_LIBRARY_PATH="$PROBE_BLAS:${LD_LIBRARY_PATH:-}"
     fi
     export OPENBLAS_NUM_THREADS="$workers"
     python3 -u "$here/retention.py" probe cue --folds "$fold" --arms "$arm"
    )
  done
  echo "PAIR_READY $fold"
done
python3 -u "$here/delayed_eval.py" report cue
python3 -u "$here/retention.py" report cue
echo DELAYED_DONE
