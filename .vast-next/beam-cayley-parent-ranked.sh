#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-parent-ranked
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
prior=/root/snn-cayley-parent-direct
mkdir -p build cayley-output
for object in full_forward full_inference native_plan native_relay full_backward full_transport; do
    cp "$prior/build/$object.o" build/
done
if [[ ${SNN_RANKED_USE_PREBUILT_MODEL:-0} != 1 ]]; then
    bash training/shd/build_full.sh build support-model > build-support.log 2>&1 || { tail -n 40 build-support.log; exit 1; }
fi
SHD_INFERENCE_LINK_BASE="$PWD/build" bash training/shd/build_full.sh build beam-link > build-link.log 2>&1 || { tail -n 40 build-link.log; exit 1; }
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv
timeout -k 10s 120s ./build/beam_train frontier-direct-probe cayley-output/fixed_before \
    "$prior/cayley-output" "$prior/cayley-output/latest"
cat cayley-output/fixed_before/fixed_frontier_summary.csv
timeout -k 20s 900s ./build/beam_train frontier-parent-ranked cayley-output "$prior/cayley-output"
timeout -k 10s 120s ./build/beam_train frontier-direct-probe cayley-output/fixed_with_ranked \
    "$prior/cayley-output" "$prior/cayley-output/latest" cayley-output
if [[ -f cayley-output/latest/selection.txt ]] && \
   [[ $(head -n 1 cayley-output/selection.txt) == $(head -n 1 cayley-output/latest/selection.txt) ]]; then
    for tensor in selected.f32le projection.f32le joint_decoder.f32le; do
        ln -f "cayley-output/$tensor" "cayley-output/latest/$tensor"
    done
fi
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
