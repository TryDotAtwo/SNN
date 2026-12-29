#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-frontier-window
export PATH="/usr/local/cuda/bin:/root/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64"

original=/root/snn-cayley-linear/cayley-output
trace=results/beam/topspin8/cayley_learning_ablation/cayley-output/fixed_parent_frontiers/carry_no_bellman/fixed_frontier_trace.csv
output=window_continuation
mkdir -p "$output"
trap 'rc=$?; printf "%s\n" "$rc" > "$output/run.exit"' EXIT

for spec in 24-100 16-100 16-50; do
    directory="$PWD/build-$spec"
    flags=()
    if [[ "$spec" == 16-* ]]; then
        flags+=(--cfg frontier_slots16)
    fi
    if [[ "$spec" == 16-50 ]]; then
        flags+=(--cfg frontier_ticks50)
    fi
    rustc --edition 2021 -O "${flags[@]}" training/beam/beam_train.rs \
        -L "native=$directory" -l dylib=shd_cuda \
        -C 'link-arg=-Wl,-rpath,$ORIGIN' -o "$directory/frontier_variant"
done

# Finish the current paired training before timing anything on the same GPU.
while [[ ! -s consistency_full/run.exit ]] && pgrep -f '^./build/frontier_consistency frontier-window-consistency' >/dev/null; do
    sleep 3
done

for spec in 24-100 16-100 16-50; do
    export LD_LIBRARY_PATH="$PWD/build-$spec:/usr/local/cuda/lib64"
    timeout -k 10s 180s "./build-$spec/frontier_variant" frontier-window \
        "$output/layout-$spec" "$original/selected.f32le" "$original/projection.f32le" \
        "$trace" 768 0 --tie-input "--training-replay=$output/training_boards.txt" \
        > "$output/layout-$spec.log" 2>&1
done

export LD_LIBRARY_PATH="$PWD/build-24-100:/usr/local/cuda/lib64"
timeout -k 10s 180s ./build-24-100/frontier_variant frontier-window-slotfit \
    "$output/slotfit" "$original/selected.f32le" "$original/projection.f32le" \
    tied_ab/tied_projection.f32le "$trace" 768 > "$output/slotfit.log" 2>&1
