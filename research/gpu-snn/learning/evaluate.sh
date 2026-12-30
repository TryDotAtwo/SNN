#!/usr/bin/env bash
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
work=${1:?usage: bash evaluate.sh /absolute/work split [data]}
split=${2:?split}
data=${3:-queries/0}
cd -- "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset SNN_PARTITION STUDY_TRAIN_ARM SNN_RETAIN STUDY_SPLIT
for arm in connected partitioned; do
  extra=()
  if [[ $arm == partitioned ]]; then extra=(--partition "$PWD/partition.txt"); fi
  out="$data/$arm-$split"
  python3 "$L/score.py" build "$data" --models "$arm" --split "$split" --out "$out" "${extra[@]}"
  awk -F, 'NR==1 || ($6=="all" && $7=="all")' "$out/summary.csv"
done
