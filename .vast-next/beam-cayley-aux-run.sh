#!/usr/bin/env bash
set -euo pipefail

cd "${SNN_CAYLEY_ROOT:-/root/snn-cayley-aux}"
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
mode=${1:?control or joint}
mkdir -p cayley-output
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit --format=csv > cayley-output/gpu.csv
if [[ ${SNN_CAYLEY_PREBUILT:-0} != 1 ]]; then
    if ! command -v rustc >/dev/null; then
        curl --retry 3 --max-time 120 --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
    fi
    rustc --version
    nvcc --version
    reuse=${SNN_CAYLEY_NATIVE_OBJECTS:-}
    if [[ -n "$reuse" ]]; then
        mkdir -p build
        for object in full_forward full_inference native_plan native_relay full_backward full_transport; do
            cp "$reuse/$object.o" build/
        done
        bash training/shd/build_full.sh build support-model > build-support.log 2>&1 || { tail -n 40 build-support.log; exit 1; }
    else
        bash training/shd/build_full.sh build support > build-support.log 2>&1 &
        support=$!
        build_status=0
        bash training/shd/build_full.sh build beam-prepare > build-prepare.log 2>&1 || build_status=1
        wait "$support" || build_status=1
        if [[ "$build_status" -ne 0 ]]; then
            tail -n 40 build-support.log build-prepare.log
            exit "$build_status"
        fi
    fi
    SHD_INFERENCE_LINK_BASE="$PWD/build" bash training/shd/build_full.sh build beam-link > build-link.log 2>&1 || { tail -n 40 build-link.log; exit 1; }
fi
case "$mode" in
    control|joint)
        timeout -k 15s 1500s ./build/beam_train frontier-cayley-aux cayley-output checkpoint/selected.f32le checkpoint/projection.f32le "$mode"
        ;;
    residual)
        previous=${SNN_CAYLEY_RESUME_DIRECTORY:?missing joint reconstruction checkpoint}
        previous_status="$(dirname "$previous")/run.exit"
        timeout 600s bash -c 'until test -s "$1"; do sleep 5; done; test "$(cat "$1")" = 0' _ "$previous_status"
        ./build/beam_train frontier-cayley-history cayley-output/history-validation "$previous/selected.f32le" "$previous/projection.f32le" validation
        timeout -k 15s 1500s ./build/beam_train frontier-cayley-residual cayley-output "$previous/selected.f32le" "$previous/projection.f32le" "$previous/decoder.f32le"
        ;;
    *)
        exit 2
        ;;
esac
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
