#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export SHD_CUDA_ARCH="${SHD_CUDA_ARCH:-sm_89}" SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64
mode=${1:?train|front}
dir="$PWD/cube-$mode"
mkdir -p "$dir"
flags=(--edition 2021 -O --cfg native_snn --cfg pure_cube -L "native=$dir" -l dylib=shd_cuda -C 'link-arg=-Wl,-rpath,$ORIGIN')
if [[ ${SHD_CUBE_PATH:-0} == 1 ]]; then
    flags+=(--cfg cube_path)
fi
case "$mode" in
 train) export SHD_CUBE_TRAIN=1 SHD_CUBE_LOCAL_PARTIALS="${SHD_CUBE_LOCAL_PARTIALS:-1}"
        flags+=(--cfg cube_batch) ;;
 front) export SHD_CUBE_COUNTS=1
        flags+=(--cfg cube_frontier --cfg cube_gpu_io --cfg matched_cube -l dylib=cube_big)
        nvcc -O3 -std=c++17 -arch="$SHD_CUDA_ARCH" -DCUBE_MATCH_CORE=1 -Xcompiler=-fPIC -shared training/beam/cube_matched.cu -lcublas -o "$dir/libcube_big.so" ;;
 *) exit 2 ;;
esac
if [[ "${2:-all}" == all ]]; then bash training/shd/build_full.sh "$dir" beam-prepare; fi
if [[ "${2:-all}" != rust ]]; then bash training/shd/build_full.sh "$dir" beam-link; fi
rustc "${flags[@]}" training/beam/cube_pilot.rs -o "$dir/run"
