#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-linear
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
native=/root/snn-cayley-speed/build
export LD_LIBRARY_PATH="$native:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
initial=/root/snn-cayley-aux/cayley-output
mkdir -p build cayley-output
rustc --edition 2021 -O training/beam/beam_train.rs -L "native=$native" -l dylib=shd_cuda -o build/beam_train
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv
timeout -k 15s 1200s ./build/beam_train frontier-cayley-linear cayley-output "$initial/selected.f32le" "$initial/projection.f32le" "$initial/decoder.f32le"
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
