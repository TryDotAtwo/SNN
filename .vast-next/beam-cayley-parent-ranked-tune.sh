#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-parent-ranked-tune
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
ranked=/root/snn-cayley-parent-ranked
direct=/root/snn-cayley-parent-direct/cayley-output
export LD_LIBRARY_PATH="$ranked/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=compact
mkdir -p cayley-output
rustc --edition 2021 -O training/beam/beam_train.rs -L "native=$ranked/build" -l dylib=shd_cuda -o beam_train
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv
timeout -k 20s 900s ./beam_train frontier-parent-ranked cayley-output "$ranked/cayley-output/latest" 24 6 0.00003 96
timeout -k 10s 120s ./beam_train frontier-direct-probe cayley-output/fixed_with_tuned \
    "$direct" "$direct/latest" cayley-output
if [[ -f cayley-output/latest/selection.txt ]] && \
   [[ $(head -n 1 cayley-output/selection.txt) == $(head -n 1 cayley-output/latest/selection.txt) ]]; then
    for tensor in selected.f32le projection.f32le joint_decoder.f32le; do
        ln -f "cayley-output/$tensor" "cayley-output/latest/$tensor"
    done
fi
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
