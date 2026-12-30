#!/usr/bin/env bash
# Fresh Linux/CUDA machine, no provisioning or publication.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
W=${1:?usage: bash reproduce.sh /absolute/new/work}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
bash "$L/prepare.sh" "$W"
bash "$L/train.sh" "$W"
bash "$L/evaluate.sh" "$W" valid
cd "$W"
bash "$L/evaluate.sh" "$PWD" test
python3 "$L/score.py" build queries/0 --models connected --split valid --ablate 29 27 30 7 --out queries/0/cuts >cuts.log 2>&1
echo CUTS
python3 "$L/transfer.py" transfer --seed 1 --reference queries/0
bash "$L/train.sh" "$PWD" transfer
bash "$L/evaluate.sh" "$PWD" test transfer
python3 "$L/score.py" build queries/0 --models connected --library async --split valid --out queries/0/async-valid >asynceval.log 2>&1
python3 "$L/evidence.py" | tee evidence.log
python3 "$L/direct.py" queries/0 transfer --model connected --out direct-summary.csv
