#!/usr/bin/env bash
# Run on a CUDA study host with dependencies available. No lease or upload.
set -euo pipefail
R=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$R/../../.." && pwd)
mode=${1:?usage: bash run.sh query|voice|both fresh-directory /path/to/python-with-torch}
work=${2:?fresh directory required}
torch=${3:?interpreter with NumPy, SciPy, requests and CPU torch}
case "$mode" in query|voice|both) ;; *) echo "unknown workload"; exit 2;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset SNN_PARTITION STUDY_TRAIN_ARM SNN_RETAIN STUDY_SPLIT
mkdir -- "$work"
cd -- "$work"
flags=(-O2 -std=c++17 -DHYBRID_REGION_RESIDENT_CTAS=46
       -DHYBRID_REGION_COMPUTE_WARPS=12 -DHYBRID_REGION_CAPACITY_GROUPS=12
       -I"$repo/.vast-next/inside_fold_schedule")
g++ "${flags[@]}" -x c++ -DSTUDY_EXPORT "$R/overlay.hpp" -o graph_export
./graph_export >native.txt
python3 -u "$R/partition.py" native.txt partition.txt | tee partition.log
SNN_PARTITION="$PWD/partition.txt" ./graph_export >isolated.txt
g++ "${flags[@]}" "$R/shape.cpp" -o shape
./shape >joint-shape.csv 2>shape.log
SNN_PARTITION="$PWD/partition.txt" ./shape >blocks-shape.csv 2>>shape.log
cat shape.log
python3 -u "$R/build.py" build >build.log 2>&1
python3 "$R/bundles.py" . geometry

if [[ $mode == both || $mode == voice ]]; then
  # VidTIMIT remains private. Terms, citations and split in protocol.md.
  python3 -u "$R/vidtimit.py" private
  python3 -u "$R/panels.py" . | tee panels.log
  "$torch" "$R/compact.py" trials
  python3 "$R/paired.py" trials --arms profile compact --out pilot
  python3 - <<'PY' | tee voices.log
import csv
with open('pilot/summary.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['condition']=='mix' and r['same_group']=='all' and r['fold']=='all']
for r in rows: print('INPUT',r['arm'],r['n'],r['correct'],r['both'],r['wrong'],r['full'])
assert any(int(r['both'])>int(r['wrong']) and int(r['full'])>0 for r in rows)
PY
  python3 -u "$R/evaluate.py" build trials --arms joint blocks --counts --splits train valid test >voice-runs.log 2>&1
  python3 "$R/witness.py" trials report
  "$torch" -u "$R/probe.py" trials | tee probe.log
  "$torch" "$R/flat.py" trials
  arms=(profile compact flatfit input-bin joint joint-bin joint-gap blocks blocks-bin blocks-gap)
  python3 "$R/paired.py" trials --arms "${arms[@]}" --out report
  python3 "$R/summarize.py" trials report --arms "${arms[@]}"
  python3 "$R/overview.py" . voice
  python3 "$R/bundles.py" . voices
  "$torch" -u "$R/receiver.py" build receiver >receiver.log 2>&1
  "$torch" "$R/template.py" . >template-summary.csv
  "$torch" -u "$R/restore_voice.py" . | awk '/^AGGREGATES$/ {csv=1; next} csv' >restored-summary.csv
  python3 "$R/bundles.py" . transfer
fi

if [[ $mode == both || $mode == query ]]; then
  d=queries/0
  g++ -O3 -march=native -std=c++17 "$R/explicit.cpp" -o explicit
  python3 -u "$R/query.py" queries | tee logic.log
  ./explicit "$d/ports.txt" "$d/test.u8" "$d/explicit-test.csv" | tee -a logic.log
  python3 "$R/learn.py" "$d" | tee identified.log
  python3 -u "$R/evaluate.py" build queries --folds 0 --arms joint blocks --counts --splits train test >logical-runs.log 2>&1
  python3 -u "$R/witness.py" queries logical-report --folds 0 | tee query-readout.log
  python3 "$R/residual.py" "$d"
  python3 "$R/paired.py" queries --folds 0 --arms explicit joint blocks joint-external blocks-external joint-late blocks-late joint-boundary blocks-boundary --out logical-report
  python3 "$R/limits.py" "$d/ports.txt" blocks-shape.csv logical-report/bounds.csv
  "$torch" -u "$R/oracle.py" "$d" logical-report | tee oracle.log
  python3 "$R/overview.py" . query
  python3 -u "$R/crossover.py" build "$d" crossover | tee crossover.log
  ./explicit "$d/learned.txt" crossover/test.u8 crossover/explicit-test.csv
  python3 "$R/effect.py" crossover
  python3 "$R/bundles.py" . query_results query_traces crossover effects
  python3 -u "$R/age.py" . | tee age.log
  python3 "$R/site_offset.py" .
  python3 -u "$R/families.py" . | tee families.log
  python3 -u "$R/split_fields.py" . | tee fields.log
  python3 -u "$R/split_drive.py" . >drive.log 2>&1
  python3 -u "$R/split_ports.py" . >ports.log 2>&1
fi

if [[ $mode == both ]]; then
  python3 "$R/bundles.py" . supplement
fi
