#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build=${1:?usage: bash fits_build.sh BUILD_DIR}
mkdir -p "$build"
build=$(cd -- "$build" && pwd)
arch=${FITS_ARCH:-86}

nvcc -std=c++17 -O3 -arch="sm_$arch" -Xcompiler=-fPIC -shared \
    -DEVENT_CELL_KIND="${EVENT_CELL_KIND:-0}" \
    -DEVENT_INPUT_GAIN="${EVENT_INPUT_GAIN:-1}" \
    -DFITS_NEURONS="${FITS_NEURONS:-1059840}" -DSNN_OUTPUT_CLASSES="${SNN_OUTPUT_CLASSES:-20}" \
    -DFITS_FIRST_WIDTH="${FITS_FIRST_WIDTH:-128}" -DFITS_TILE_WIDTH="${FITS_TILE_WIDTH:-65536}" \
    "$source_dir/fits_cuda.cu" -lcublas -o "$build/libshd_cuda.so"
rustc --edition 2021 -O -D warnings "$source_dir/shd_train.rs" \
    -L "native=$build" -l dylib=shd_cuda '-C' 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/shd_train"
