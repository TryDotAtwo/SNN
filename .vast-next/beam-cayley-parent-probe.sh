#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-parent-probe
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export SHD_INFERENCE_SCHEDULE=compact
base=/root/snn-cayley-parent-stream-v2
linear=/root/snn-cayley-linear/cayley-output
export LD_LIBRARY_PATH="$base/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p training
cp -r "$base/training/beam" training/
cp frontier_parent_probe.rs training/beam/
sed -i 's/^    fn beam_parent_stream(/    pub(super) fn beam_parent_stream(/' training/beam/frontier_parent_stream.rs
sed -i '/^mod frontier_parent_stream;/a mod frontier_parent_probe;' training/beam/beam_train.rs
sed -i '/Some("frontier-parent-stream") =>/a\        Some("frontier-parent-probe") => return frontier_parent_probe::run(\&args[2..]),' training/beam/beam_train.rs
rustc --edition 2021 -O training/beam/beam_train.rs -L "native=$base/build" -l dylib=shd_cuda -o beam_train
timeout -k 10s 120s ./beam_train frontier-parent-probe fixed_frontier.csv \
    "$base/cayley-output/selected.f32le" "$base/cayley-output/projection.f32le" \
    "$linear/selected.f32le" "$linear/projection.f32le"
cat fixed_frontier.csv
