#!/usr/bin/env bash
set -euo pipefail

cd /root/snn-cayley-learning-ablation
trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
native=/root/snn-cayley-parent-progress/build
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$native:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p build cayley-output
rustc --edition 2021 -O training/beam/beam_train.rs -L "native=$native" \
    -l dylib=shd_cuda -o build/beam_train
nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv > cayley-output/gpu.csv

parent=/root/snn-cayley-parent-direct/cayley-output
scalar=/root/snn-cayley-linear/cayley-output
case ${1:-} in
    parent)
        for arm in carry_bellman carry_no_bellman layer_reset_no_bellman; do
            options=(--allow-initial)
            if [[ $arm != carry_bellman ]]; then options+=(--no-bellman); fi
            if [[ $arm == layer_reset_no_bellman ]]; then options+=(--reset-layer); fi
            printf '\nRunning %s\n' "$arm"
            timeout -k 15s 600s ./build/beam_train frontier-parent-ranked "cayley-output/$arm" \
                "$parent" 24 3 0.0001 0 "${options[@]}"
        done
        ;;
    scalar)
        for arm in detached joint; do
            printf '\nRunning scalar_%s\n' "$arm"
            timeout -k 15s 600s ./build/beam_train frontier-cayley-scalar-aux "cayley-output/scalar_$arm" \
                "$scalar/selected.f32le" "$scalar/projection.f32le" "$scalar/decoder.f32le" "$arm" 3 2048
        done
        ;;
    frontier-detached|frontier-joint)
        arm=${1#frontier-}
        timeout -k 15s 600s ./build/beam_train frontier-cayley-scalar-aux \
            "cayley-output/scalar_frontier_$arm" "$scalar/selected.f32le" "$scalar/projection.f32le" \
            "$scalar/decoder.f32le" "$arm" 3 2048 --own-frontier
        ;;
    fixed)
        reference=/root/snn-cayley-parent-ranked-tune/cayley-output/fixed_with_tuned
        fixed=cayley-output/fixed_parent_frontiers
        mkdir -p "$fixed"
        cp "$reference/fixed_frontier_summary.csv" "$fixed/reference_summary.csv"
        for arm in carry_bellman carry_no_bellman layer_reset_no_bellman; do
            if [[ $arm != layer_reset_no_bellman ]] && grep -qx 'epoch=0' "cayley-output/$arm/selection.txt"; then
                continue
            fi
            output="$fixed/$arm"
            mkdir -p "$output"
            cp "$reference/fixed_frontier_trace.csv" "$output/"
            options=()
            if [[ $arm == layer_reset_no_bellman ]]; then options+=(--reset-layer); fi
            timeout -k 10s 120s ./build/beam_train frontier-direct-probe "$output" \
                "$parent" "$parent/latest" "cayley-output/$arm" "${options[@]}"
        done
        ;;
    repeat)
        output=cayley-output/parent_live_repeats
        timeout -k 10s 120s ./build/beam_train frontier-parent-ranked-eval "$output/initial" "$parent"
        for arm in carry_bellman carry_no_bellman layer_reset_no_bellman; do
            if [[ $arm != layer_reset_no_bellman ]] && grep -qx 'epoch=0' "cayley-output/$arm/selection.txt"; then
                continue
            fi
            options=()
            if [[ $arm == layer_reset_no_bellman ]]; then options+=(--reset-layer); fi
            timeout -k 10s 120s ./build/beam_train frontier-parent-ranked-eval \
                "$output/$arm" "cayley-output/$arm" "${options[@]}"
        done
        ;;
    *)
        printf 'usage: %s parent|scalar|frontier-detached|frontier-joint|fixed|repeat\n' "$0" >&2
        exit 2
        ;;
esac

first=1
for file in cayley-output/*/test_summary.csv; do
    arm=$(basename "$(dirname "$file")")
    if [[ $first == 1 ]]; then
        printf 'arm,%s\n' "$(head -n 1 "$file")"
        first=0
    fi
    awk -v arm="$arm" 'NR > 1 { print arm "," $0 }' "$file"
done > cayley-output/test_summary.csv
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
