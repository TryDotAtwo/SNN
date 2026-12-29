#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-history
timeout 1000s bash -c 'until test -s run.exit; do sleep 5; done; test "$(cat run.exit)" = 0'
base=/root/snn-cayley-residual
export LD_LIBRARY_PATH="$base/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if ! grep -qx 'epoch=0' "$base/cayley-output/selection.txt"; then
    "$base/build/beam_history" frontier-cayley-history affine-validation "$base/cayley-output/selected.f32le" "$base/cayley-output/projection.f32le" validation
fi
