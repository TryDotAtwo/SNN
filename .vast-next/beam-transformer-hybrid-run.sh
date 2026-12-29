#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-frontier-window
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
job="$PWD/transformer-hybrid-results"
build="$PWD/build-hybrid"
mkdir -p "$job"
trap 'code=$?; printf "%s\n" "$code" > "$job/run.exit"' EXIT
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > "$job/gpu.csv"
lscpu | sed -n '/Model name:/p' > "$job/cpu.txt"
SHD_INFERENCE_LINK_BASE="$build" bash training/shd/build_full.sh "$build" beam-link > "$job/link.log" 2>&1
timeout -k 20s 600s "$build/beam_train" frontier-transformer "$job/ordinary" - 30 6144 1000000 --width=24 --mode=baseline 2>&1 | tee "$job/ordinary.log"
timeout -k 20s 1800s "$build/beam_train" frontier-transformer "$job/hybrid" quality_snn_dense/selected.f32le 6 6144 1000000 --width=24 --mode=hybrid --hybrid-from="$job/ordinary/transformer_only.f32le" 2>&1 | tee "$job/hybrid.log"
