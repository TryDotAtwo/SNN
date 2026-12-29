#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-threshold
test -e bootstrap.ready
deadline=$(cat /root/.snn-gpu-stop-deadline)
bin=build/shd_train_full
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"

for mode in shared module; do
    stem="results/pilot-$mode"
    "$bin" --model "full-threshold-$mode" --seed 1 --train data/train.bin --batch 16 --epochs 1 \
        --lr 0.0001 --pilot-samples 64 --out "$stem" >"$stem.log" 2>&1
    if ! grep -Eq 'moved_from_init=[1-9][0-9]*' "$stem.log"; then
        echo "no FP32 master threshold changed in the $mode smoke" >&2
        exit 1
    fi
done

time_bench() {
    local logical_mode=$1 checkpoint=$2 seed=$3 scenario=$4 samples=$5
    local model="full-threshold-$logical_mode"
    local dest="results/timing-s$seed-$scenario"
    local storage=()
    case "$logical_mode" in
        fixed) model=full ;;
        constant|registers)
            model=full-threshold-module
            storage=(--threshold-storage "$logical_mode")
            ;;
    esac
    "$bin" --model "$model" --test data/test.bin --seed "$seed" --benchmark-checkpoint "$checkpoint" \
        --benchmark-warmup 32 --benchmark-samples "$samples" "${storage[@]}" --out "$dest" >"$dest.log" 2>&1
}

for seed in 1 2 3; do
    began=$(date +%s)
    if ((seed > 1 && began + pair_elapsed + 600 >= deadline)); then
        echo "remaining reserved time cannot fit another pair"
        break
    fi
    order=(shared module)
    if ((seed % 2 == 0)); then order=(module shared); fi
    for mode in "${order[@]}"; do
        dest="results/paired-s$seed-$mode"
        "$bin" --model "full-threshold-$mode" --seed "$seed" --train data/train.bin --test data/test.bin \
            --batch 16 --epochs 12 --lr 0.0001 --out "$dest" >"$dest.log" 2>&1
    done
    module="results/paired-s$seed-module/weights.f32le"
    shared="results/paired-s$seed-shared/weights.f32le"
    build/verify_full_inference "$module" >"results/inference-parity-s$seed.log" 2>&1
    sha256sum "$shared" "$module" >"results/paired-s$seed.SHA256"
    for mode in shared constant registers; do
        checkpoint=$module
        if [[ "$mode" == shared ]]; then checkpoint=$shared; fi
        time_bench "$mode" "$checkpoint" "$seed" "$mode-all" 2264
    done
    for round in 1 2 3; do
        order=(shared constant registers)
        if ((round % 2 == 0)); then order=(registers constant shared); fi
        if ((seed == 1)); then
            time_bench fixed fixed-baseline.f32le "$seed" "fixed-$round" 512
        fi
        for mode in "${order[@]}"; do
            checkpoint=$module
            if [[ "$mode" == shared ]]; then checkpoint=$shared; fi
            time_bench "$mode" "$checkpoint" "$seed" "$mode-$round" 512
        done
    done
    pair_elapsed=$(($(date +%s) - began))
    printf 'seed %s finished in %s s\n' "$seed" "$pair_elapsed"
    touch "results/paired-s$seed.ready"
done
test -e results/paired-s1.ready
touch results/threshold-run.finished
