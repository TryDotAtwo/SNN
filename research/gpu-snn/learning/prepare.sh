#!/usr/bin/env bash
# Fresh remote work directory, source tree remains unchanged.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
R="$L/../recall"
repo=$(cd -- "$L/../../.." && pwd)
work=${1:?usage: bash prepare.sh /absolute/new/work}
[[ $work == /* ]]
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
python3 -u "$R/query.py" queries | tee input.log
python3 -u "$R/build.py" build >build.log 2>&1
nvcc -arch=native "${flags[@]}" -x cu -DHYBRID_REGION_SCHEDULER_LAYOUT=1 -I"$repo" \
    -c "$L/layout.cpp" -o layout.o
nvcc layout.o -Lbuild/clock -lshd_cuda -Xlinker -rpath -Xlinker "$PWD/build/clock" -o layout
./layout connected 2
SNN_PARTITION="$PWD/partition.txt" ./layout partitioned 2
echo "READY"
