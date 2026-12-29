#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-frontier-window
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$PWD/build-hybrid:${LD_LIBRARY_PATH:-}"
job="$PWD/transformer-hybrid-results"
trap 'code=$?; printf "%s\n" "$code" > "$job/comparison.exit"' EXIT
for ((attempt = 0; attempt < 160; attempt++)); do
    if [[ -s $job/run.exit ]]; then break; fi
    sleep 8
done
[[ -s $job/run.exit && $(<"$job/run.exit") == 0 ]]
[[ -s build-hybrid-replay/build.exit && $(<build-hybrid-replay/build.exit) == 0 ]]
while [[ ! -s $job/ordinary-dense.exit ]]; do sleep 3; done
if [[ $(<"$job/ordinary-dense.exit") == 0 ]]; then
    ./build-hybrid-replay/beam_train frontier-transformer "$job/ordinary_dense_retime" "$job/ordinary_dense/transformer_only.f32le" --evaluate-baseline
fi
threshold="$(awk -F= '$1=="adaptive_threshold" { print $2 }' "$job/hybrid/selection.txt")"
if [[ $threshold == fixed_100_fallback ]] || ! awk -F, -v threshold="$threshold" '$1=="validation" && $2==sprintf("hybrid_adaptive_%.2f", threshold) && $10<=90 { found=1 } END { exit !found }' "$job/hybrid/policies.csv"; then
    ./build-hybrid-replay/beam_train frontier-transformer "$job/adaptive_replay" - "--evaluate-adaptive=$job/hybrid"
fi
