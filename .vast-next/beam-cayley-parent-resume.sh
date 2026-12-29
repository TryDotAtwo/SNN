#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-parent-resume-e4-e6
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
prior=/root/snn-cayley-parent-joint
teacher=/root/snn-cayley-linear/cayley-output
export LD_LIBRARY_PATH="$prior/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
mkdir -p cayley-output
rustc --edition 2021 -O training/beam/beam_train.rs -L "native=$prior/build" -l dylib=shd_cuda -o beam_train
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv
timeout -k 20s 900s ./beam_train frontier-parent-joint cayley-output \
    "$teacher/selected.f32le" "$teacher/projection.f32le" "$teacher/decoder.f32le" \
    "$prior/cayley-output" 3 3
if [[ $(head -n 1 cayley-output/selection.txt) == $(head -n 1 cayley-output/latest/selection.txt) ]]; then
    for tensor in selected.f32le projection.f32le joint_decoder.f32le; do
        ln -f "cayley-output/$tensor" "cayley-output/latest/$tensor"
    done
fi
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
