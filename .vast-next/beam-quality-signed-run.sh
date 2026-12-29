#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-frontier-window
export PATH="/usr/local/cuda/bin:/root/.cargo/bin:$PATH"
export SHD_INFERENCE_SCHEDULE=compact
export SHD_INFERENCE_COUNT=packed-signed-mod
build="$PWD/build-quality-signed"
export LD_LIBRARY_PATH="$build:/usr/local/cuda/lib64"
output=quality_snn_signed
mkdir -p "$output"
trap 'rc=$?; printf "%s\n" "$rc" > "$output/run.exit"' EXIT

bash training/shd/build_full.sh "$build" inference
SHD_INFERENCE_LINK_BASE="$build" bash training/shd/build_full.sh "$build" beam-link
timeout -k 10s 420s "$build/beam_train" frontier-quality-signed "$output" \
    quality_snn_dense/selected.f32le quality_snn_dense/projection.f32le 12288 1000000 2048
