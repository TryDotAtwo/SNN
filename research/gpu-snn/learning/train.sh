#!/usr/bin/env bash
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
work=${1:?usage: bash train.sh /absolute/work}
cd -- "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
data=${2:-queries/0}
unset SNN_PARTITION STUDY_TRAIN_ARM SNN_RETAIN STUDY_SPLIT
for arm in connected partitioned; do
  python3 -u "$L/fit.py" "$arm" "$data" "$arm" | tee "$data/$arm-fit.log"
done
