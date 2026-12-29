#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-leak
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=packed

frozen=inputs/weights.f32le
trainer=build/shd_train_full
epochs=${2:-20}
[[ "$epochs" =~ ^[1-9][0-9]*$ ]]
first_seed=${SHD_FIRST_SEED:-1}
last_seed=${SHD_LAST_SEED:-$first_seed}
[[ "$first_seed" =~ ^[123]$ && "$last_seed" =~ ^[123]$ && "$first_seed" -le "$last_seed" ]]

if [[ "${1:-}" == build ]]; then
    if ! command -v h5c++ >/dev/null; then
        apt-get -o DPkg::Lock::Timeout=60 update
        DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=60 install --no-install-recommends -y libhdf5-dev
    fi
    printf '%s\n' \
        'd47c9825dee33347913e8ce0f2be08b0  inputs/shd_train.h5.gz' \
        '3062a80ec0c5719404d5b02e166543b1  inputs/shd_test.h5.gz' | md5sum -c -
    printf '%s\n' 'a882783a3ca6883eccb2a1644dedf3866ada2b1615aecf8de2adea0f1a067626  inputs/weights.f32le' | sha256sum -c -
    mkdir -p data build results
    gzip -dc inputs/shd_train.h5.gz >data/train.h5 &
    train_unpack=$!
    gzip -dc inputs/shd_test.h5.gz >data/test.h5 &
    test_unpack=$!
    bash source/training/shd/build_full.sh build prepare >results/build-prepare.log 2>&1
    bash source/training/shd/build_full.sh build >results/build-link.log 2>&1
    nvcc -O3 -std=c++17 -arch=sm_86 -Isource -Isource/training/shd \
        source/training/shd/verify_full_inference.cu -Lbuild -lshd_cuda \
        -o build/verify_full_inference >results/build-parity.log 2>&1
    cuobjdump --dump-resource-usage build/full_inference.o >results/inference-resources.txt
    cuobjdump --dump-sass build/full_inference.o >results/inference.sass
    nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
    nvcc --version >results/nvcc-version.txt
    wait "$train_unpack"
    wait "$test_unpack"
    build/prepare_shd train data/train.h5 data/train.bin 140 >results/data-train.log
    build/prepare_shd test data/test.h5 data/test.bin 140 >results/data-test.log
    dataset_digests=$(printf '%s\n' '35cd63a0252bc5d42f296f4b9d1b56776ea6b7a3b7539997f1c411b7fbe17123  data/train.bin' '1fdf7a2777ceb82b0b6e00b36cd757fd3a3681dae94eaf1d7eeebe38070f5739  data/test.bin')
    printf '%s\n' "$dataset_digests" | sha256sum -c -
    { sha256sum "$trainer" build/libshd_cuda.so "$frozen"; printf '%s\n' "$dataset_digests"; } >results/runtime.SHA256
    if [[ "${SHD_VERIFY_LEAK_GRADIENT:-0}" == 1 ]]; then
        nvcc -O3 -std=c++17 -arch=sm_86 -Isource -Isource/training/shd \
            source/training/shd/verify_full_leak.cu source/training/shd/full_backward.cu \
            -o build/verify_full_leak >results/build-leak-gradient.log 2>&1
        build/verify_full_leak >results/leak-gradient.log 2>&1
    fi
    touch build.ready
    exit 0
fi

[[ "${1:-}" == run && -e build.ready ]]
threshold_bytes=$((13248 * 4))
threshold_offset=$(($(stat -c %s "$frozen") - threshold_bytes))
tail -c "$threshold_bytes" "$frozen" >results/frozen-thresholds.f32le
sha256sum results/frozen-thresholds.f32le >results/frozen-thresholds.SHA256

model() {
    case "$1" in
        fixed|shared) printf 'full-leak-%s\n' "$1" ;;
        constant|registers) printf 'full-leak-module\n' ;;
    esac
}

measure() {
    local seed=$1 mode=$2 checkpoint=$3 tag=$4 samples=$5
    local target="results/${tag}-s$seed-$mode"
    local storage=()
    if [[ "$mode" == constant || "$mode" == registers ]]; then storage=(--leak-storage "$mode"); fi
    "$trainer" --model "$(model "$mode")" --seed "$seed" --test data/test.bin \
        --benchmark-checkpoint "$checkpoint" --benchmark-warmup 32 --benchmark-samples "$samples" \
        "${storage[@]}" --out "$target" >"$target.log" 2>&1
}

for ((seed = first_seed; seed <= last_seed; ++seed)); do
    order=(fixed constant shared)
    if ((seed % 2 == 0)); then order=(constant fixed shared); fi
    for mode in "${order[@]}"; do
        target="results/learn-s$seed-$mode"
        if [[ -e "$target.ready" ]]; then continue; fi
        "$trainer" --model "$(model "$mode")" --seed "$seed" --train data/train.bin \
            --batch 16 --epochs "$epochs" --lr 0.0001 --frozen-thresholds "$frozen" \
            --out "$target" >"$target.log" 2>&1
        checkpoint="$target/weights.f32le"
        cmp results/frozen-thresholds.f32le \
            <(dd if="$checkpoint" iflag=skip_bytes,count_bytes skip="$threshold_offset" count="$threshold_bytes" status=none)
        if [[ "$mode" != fixed ]]; then
            grep -Eq '^leaks=[0-9]+ moved_from_init=[1-9][0-9]*' "$target.log"
        fi
        if [[ "$mode" == constant ]]; then
            build/verify_full_inference --leak-checkpoint "$checkpoint" >"results/parity-learned-s$seed.log" 2>&1
        fi
        measure "$seed" "$mode" "$checkpoint" official 2264
        touch "$target.ready"
    done

    timing_rounds=${SHD_TIMING_ROUNDS:-1}
    [[ "$timing_rounds" =~ ^[123]$ ]]
    for ((round = 1; round <= timing_rounds; ++round)); do
        order=(fixed shared constant registers)
        if ((round == 2)); then order=(registers constant shared fixed); fi
        for mode in "${order[@]}"; do
            owner=$mode
            if [[ "$mode" == registers ]]; then owner=constant; fi
            checkpoint="results/learn-s$seed-$owner/weights.f32le"
            measure "$seed" "$mode" "$checkpoint" "timing-r$round" 512
            cmp <(cut -d, -f1 "results/official-s$seed-fixed/benchmark_examples.csv" | head -n 513) \
                <(cut -d, -f1 "results/timing-r$round-s$seed-$mode/benchmark_examples.csv")
        done
    done
    for mode in shared constant; do
        cmp <(cut -d, -f1 "results/official-s$seed-fixed/benchmark_examples.csv") \
            <(cut -d, -f1 "results/official-s$seed-$mode/benchmark_examples.csv")
    done
    cp results/device.csv "results/device-s$seed.csv"
    cp results/runtime.SHA256 "results/runtime-s$seed.SHA256"
    artifact="snn-shd-leak-s$seed.tar.gz"
    tar -czf "$artifact" results/learn-s"$seed"-* results/official-s"$seed"-* \
        results/timing-r*-s"$seed"-* "results/parity-learned-s$seed.log" \
        results/frozen-thresholds.SHA256 "results/runtime-s$seed.SHA256" "results/device-s$seed.csv"
    sha256sum "$artifact" >"$artifact.SHA256"
    touch "results/seed-$seed.ready"
done
touch run.ready
