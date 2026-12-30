#!/usr/bin/env bash
set -eu -o pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$1" && pwd)
cd "$root"
p=$2
mkdir -p report
for f in 0 1 2; do
  for model in joint cut; do
    log="$root/folds/$f/$model-observe.log"
    if [ ! -f "folds/$f/$model-test-mixed.npy" ]; then
      python3 -u "$here/association.py" extract folds --build build --folds "$f" --models "$model" > "$log" 2>&1
    fi
    echo "EXTRACTED $f $model"
    (
      # Use the analysis-only BLAS installation if supplied. Leave the
      # runtime and the archived trainer alone.
      if [[ -n ${PROBE_BLAS:-} ]]; then
          export LD_LIBRARY_PATH="$PROBE_BLAS:${LD_LIBRARY_PATH:-}"
      fi
      export OPENBLAS_NUM_THREADS="$p"
      python3 -u "$here/association.py" predict folds --folds "$f" --models "$model"
      python3 -u "$here/probes.py" probe folds --folds "$f" --models "$model"
    ) >> "$log" 2>&1
    echo "DECODED $f $model"
  done
done
python3 -u "$here/association.py" report folds
python3 -u "$here/analysis.py" folds report --arms joint acute cut mono stereo spatial local input interaural joint-all joint-driven joint-indirect cut-all cut-driven cut-indirect
echo DIAGNOSTICS_DONE
