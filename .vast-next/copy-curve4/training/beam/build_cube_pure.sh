#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
build="${CUBE_BUILD_DIR:-$PWD/cube-build}"
flags=()
if [[ ${CUBE_GPU_IO:-0} == 1 ]]; then flags+=(--cfg cube_gpu_io); fi
rustc --edition=2021 -O --cfg native_snn --cfg pure_cube "${flags[@]}" training/beam/cube_pilot.rs \
    -L "native=$build" -l dylib=shd_cuda -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/cube_pure"
if (( $# > 0 )); then
    "$build/cube_pure" "$@"
fi
