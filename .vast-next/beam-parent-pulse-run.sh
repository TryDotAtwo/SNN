#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-parent-pulse
mkdir -p pulse-output
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit --format=csv > pulse-output/gpu.csv
if ! command -v rustc >/dev/null; then
    curl --retry 3 --max-time 120 --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
rustc --version
nvcc --version
printf 'Preparing CUDA objects\n'
bash training/shd/build_full.sh build beam-prepare > build-prepare.log 2>&1 &
prepare=$!
bash training/shd/build_full.sh build support > build-support.log 2>&1 &
support=$!
build_status=0
wait "$prepare" || build_status=1
wait "$support" || build_status=1
if [ "$build_status" -ne 0 ]; then
    tail -n 40 build-prepare.log build-support.log
    exit "$build_status"
fi
printf 'Linking CUDA and Rust beam runner\n'
if ! SHD_INFERENCE_LINK_BASE="$PWD/build" bash training/shd/build_full.sh build beam-link > build-link.log 2>&1; then
    tail -n 40 build-link.log
    exit 1
fi
printf 'Running TopSpin parent windows\n'
timeout -k 15s 1800s ./build/beam_train frontier-parent-pulse \
    results/beam/topspin8/state_only/beam_selected.f32le pulse-output
tar -czf pulse-output.tar.gz pulse-output
sha256sum pulse-output.tar.gz > pulse-output.tar.gz.sha256
