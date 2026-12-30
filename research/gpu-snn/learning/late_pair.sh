#!/usr/bin/env bash
# From work with the existing clock, async and small builds and both layouts.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$L/late_pair_fit.py" pair transfer/connected/fit.json
python3 "$L/late_pair_data.py" pair --seed "${1:-1}"
for model in connected partitioned; do
    flags=()
    if [[ $model == partitioned ]]; then flags=(--partition partition.txt); fi
    for lib in clock async; do
        if [[ $model == partitioned && $lib == async ]]; then continue; fi
        python3 "$L/score.py" build pair --models "$model" "${flags[@]}" \
            --library "$lib" --out "pair/$model-$lib"
    done
done
python3 "$L/reduce.py" connected pair
python3 "$L/reduce.py" partitioned pair
if [[ ! -e pair/connected-test && ! -L pair/connected-test ]]; then
    ln -s connected-clock pair/connected-test
fi
python3 "$L/measure_small.py" build pair --layout connected
python3 "$L/late_pair_cpu.py" pair
python3 "$L/late_pair_check.py" pair
python3 "$L/late_delivery.py" pair
python3 "$L/late_mean.py" pair
python3 "$L/score.py" build pair --models additive --partition partition.txt --out pair/additive-clock
