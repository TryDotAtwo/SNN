#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
build="$PWD/cube-build"
mkdir -p "$build"
flags=()
if [[ ${CUBE_MATCH_CORE:-0} == 1 ]]; then flags+=(-DCUBE_MATCH_CORE=1); fi
nvcc -O3 -std=c++17 -arch="${SHD_CUDA_ARCH:-sm_89}" "${flags[@]}" -Xcompiler=-fPIC -shared training/beam/cube_matched.cu -lcublas -o "$build/libcube_big.so"
rustc --edition=2021 -O --cfg native_snn --cfg pure_cube --cfg matched_cube training/beam/cube_pilot.rs \
    -L "native=$build" -l dylib=shd_cuda -l dylib=cube_big -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/cube_big"
if (( $# > 0 )); then
    "$build/cube_big" "$@"
fi
