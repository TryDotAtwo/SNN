#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-history
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
training=/root/snn-cayley-residual
joint=/root/snn-cayley-aux/cayley-output
residual=$training/cayley-output
runner=$training/build/beam_history
timeout 1000s bash -c 'until test -s "$1"; do sleep 5; done; test "$(cat "$1")" = 0' _ "$training/run.exit"

mkdir -p cayley-output
"$runner" frontier-cayley-history cayley-output/joint "$joint/selected.f32le" "$joint/projection.f32le" test
cp cayley-output/joint/test_summary.csv cayley-output/test_summary.csv
if ! grep -qx 'epoch=0' "$residual/selection.txt"; then
    "$runner" frontier-cayley-history cayley-output/residual-validation "$residual/selected.f32le" "$residual/projection.f32le" validation "$residual/residual.f32le"
    "$runner" frontier-cayley-history cayley-output/residual "$residual/selected.f32le" "$residual/projection.f32le" test "$residual/residual.f32le"
fi
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
