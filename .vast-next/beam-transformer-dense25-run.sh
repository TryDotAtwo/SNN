#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-frontier-window
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$PWD/build-hybrid:${LD_LIBRARY_PATH:-}"
job="$PWD/transformer-dense25-results"
build="$PWD/build-dense25"
origin="$PWD/transformer-hybrid-results/hybrid"
mkdir -p "$job" "$build"
trap 'code=$?; printf "%s\n" "$code" > "$job/run.exit"' EXIT
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > "$job/gpu.csv"
lscpu | sed -n '/Model name:/p' > "$job/cpu.txt"
rustc --edition 2021 -O training/beam/beam_train.rs -L native=build-hybrid -l dylib=shd_cuda -C 'link-arg=-Wl,-rpath,$ORIGIN/../build-hybrid' -o "$build/beam_train" > "$job/link.log" 2>&1
timeout -k 20s 3600s "$build/beam_train" frontier-transformer "$job/hybrid" "$origin/hybrid_snn.f32le" 6 40320 1000000 --mode=hybrid --width=24 --hybrid-from="$origin/hybrid.f32le" --fixed-ticks=25 2>&1 | tee "$job/hybrid.log"
