#!/bin/bash
# Separate inference-only library. Training requires the original voltage tape.
set -euo pipefail
cd "$(dirname "$0")"/../..
export SHD_CUDA_ARCH="${SHD_CUDA_ARCH:-sm_89}" SHD_INFERENCE_SCHEDULE=compact
export SHD_CUBE_COUNTS=1 SHD_ROUTE_SCALE="${SHD_ROUTE_SCALE:-64}"
export CUBE_BUILD_DIR="$PWD/cube-counts" CUBE_GPU_IO=1
if (( $# > 0 )) && [[ "$1" != pure-gpu-eval ]]; then
    echo 'Counts build supports pure-gpu-eval DIR LABEL only' >&2
    exit 2
fi
bash training/shd/build_full.sh "$CUBE_BUILD_DIR" beam-prepare
bash training/shd/build_full.sh "$CUBE_BUILD_DIR" beam-link
bash training/beam/build_cube_pure.sh "$@"
