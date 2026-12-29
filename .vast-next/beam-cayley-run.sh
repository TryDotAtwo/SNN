#!/usr/bin/env bash
set -euo pipefail

cd "${SNN_CAYLEY_ROOT:-/root/snn-cayley}"
mode=${1:-frontier-cayley}
case "$mode" in
    frontier-cayley|frontier-cayley-scalar|frontier-cayley-projection) ;;
    *) exit 2 ;;
esac
mkdir -p cayley-output
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit --format=csv > cayley-output/gpu.csv
if ! command -v rustc >/dev/null; then
    curl --retry 3 --max-time 120 --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
rustc --version
nvcc --version
bash training/shd/build_full.sh build support > build-support.log 2>&1 &
support=$!
build_status=0
if [[ -n ${SNN_CAYLEY_NATIVE_OBJECTS:-} ]]; then
    mkdir -p build
    for object in full_forward full_inference native_plan native_relay; do
        cp "$SNN_CAYLEY_NATIVE_OBJECTS/$object.o" build/
    done
else
    bash training/shd/build_full.sh build beam-prepare > build-prepare.log 2>&1 || build_status=1
fi
wait "$support" || build_status=1
if [ "$build_status" -ne 0 ]; then
    tail -n 40 build-prepare.log build-support.log
    exit "$build_status"
fi
if ! SHD_INFERENCE_LINK_BASE="$PWD/build" bash training/shd/build_full.sh build beam-link > build-link.log 2>&1; then
    tail -n 40 build-link.log
    exit 1
fi
rustc --edition 2021 -O training/beam/mlp_control.rs -o build/mlp_control
timeout -k 15s 900s ./build/beam_train "$mode" cayley-output
timeout -k 5s 60s ./build/mlp_control --cayley mlp-output
tar -czf cayley-results.tar.gz cayley-output mlp-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
