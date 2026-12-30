#!/usr/bin/env bash
# From work after concurrent.sh. No speech branch required.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$L/wave_fit.py" connected queries/0 transfer
python3 "$L/wave_data.py" queries/0 transfer --seed 1
for d in queries/0/wave transfer/wave; do
  python3 "$L/score.py" build "$d" --models ring --split test --out "$d/clock" >"$d/clock.log" 2>&1 || { tail -12 "$d/clock.log";exit 1; }
  grep ',all,all,' "$d/clock/summary.csv" | cut -d, -f5,8,9,17,18,22-23 || true
  python3 "$L/concurrent_score.py" "$d"
done
python3 "$L/polynomial.py" connected queries/0/wave transfer/wave
for d in queries/0/wave transfer/wave; do
  python3 "$L/score.py" build "$d" --models ring --library async --split test --out "$d/async" >"$d/async.log" 2>&1 || { tail -12 "$d/async.log";exit 1; }
  grep ',all,all,' "$d/async/summary.csv" | cut -d, -f5,8,9,17,18,22-23 || true
done
python3 "$L/relocate.py" partitioned queries/0 transfer
for d in queries/0/wave transfer/wave; do
  python3 "$L/score.py" build "$d/near" --models ring --partition partition.txt --library async --split test --out "$d/near/async" >"$d/near/async.log" 2>&1 || { tail -12 "$d/near/async.log"; exit 1; }
  grep ',all,all,all,' "$d/near/async/summary.csv"
done
d=queries/0/wave
python3 "$L/score.py" build "$d" --models ring --split test --ablate 27 --out "$d/no_return" >"$d/no_return.log" 2>&1 || { tail -12 "$d/no_return.log"; exit 1; }
grep ',all,all,' "$d/no_return/summary.csv" | cut -d, -f5,8,9,17,18
python3 "$L/wave_access.py" connected queries/0/wave transfer/wave
python3 "$L/wave_cpu.py" queries/0/wave transfer/wave
