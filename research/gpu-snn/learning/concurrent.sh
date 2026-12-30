#!/usr/bin/env bash
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# After reproduce.sh, from its working directory
python3 "$L/concurrent_fit.py" connected queries/0 transfer
python3 "$L/concurrent_data.py" queries/0 transfer --seed 1
for d in queries/0/concurrent transfer/concurrent; do
 python3 "$L/score.py" build "$d" --models original protected --split test --out "$d/clock" >"$d/clock.log" 2>&1 || { tail -14 "$d/clock.log"; exit 1; }
 echo "$d"
 grep -e ',all,all,all,' -e ',remote70,all,all,' -e ',remote2,all,all,' "$d/clock/summary.csv"
done
python3 "$L/concurrent_score.py" queries/0/concurrent transfer/concurrent
python3 "$L/direct.py" queries/0/concurrent transfer/concurrent --model protected --out concurrent-cpu.csv
