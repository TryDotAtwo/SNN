#!/usr/bin/env bash
# From work after reproduce.sh. The data retained in the first archive also
# suffice once the packet streams and the matching CUDA library are in place.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$L/reduce.py" connected queries/0 transfer
time nvcc -O3 -arch=native -std=c++17 -Xcompiler -fPIC --shared "$L/compact.cu" -lcublas -o build/libsmall.so
python3 "$L/measure_small.py" build queries/0 transfer --layout connected
