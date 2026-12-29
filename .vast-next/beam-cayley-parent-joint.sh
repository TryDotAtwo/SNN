#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-parent-joint
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
native=/root/snn-cayley-speed/build
linear=/root/snn-cayley-linear/cayley-output
mkdir -p build cayley-output
for object in full_forward full_inference native_plan native_relay full_backward full_transport; do
    cp "$native/$object.o" build/
done
bash training/shd/build_full.sh build support-model > build-support.log 2>&1 || { tail -n 40 build-support.log; exit 1; }
SHD_INFERENCE_LINK_BASE="$PWD/build" bash training/shd/build_full.sh build beam-link > build-link.log 2>&1 || { tail -n 40 build-link.log; exit 1; }
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv
timeout -k 20s 900s ./build/beam_train frontier-parent-joint cayley-output \
    "$linear/selected.f32le" "$linear/projection.f32le" "$linear/decoder.f32le"
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
