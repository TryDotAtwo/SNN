#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-lattice

# The original runner evaluates both other schedules first on this GPU.
job=$(cat run.pid)
while [[ ! -e run.ready ]] && kill -0 "$job" 2>/dev/null; do
    sleep 2
done
[[ -e run.ready && -e compact-build.ready ]]

LD_LIBRARY_PATH="$PWD/build-compact:${LD_LIBRARY_PATH:-}" build-compact/shd_train_full \
    --model full-adaptive-stream-lattice --seed 1 --test /root/snn-shd-adaptive/data/test.bin \
    --benchmark-checkpoint results/lattice/weights.f32le --benchmark-warmup 32 --benchmark-samples 2264 \
    --out results/official-compact >results/official-compact.log 2>&1

tar -czf lattice-results.tar.gz.tmp results
mv lattice-results.tar.gz.tmp lattice-results.tar.gz
sha256sum lattice-results.tar.gz >lattice-results.SHA256
touch all-schedules.ready
