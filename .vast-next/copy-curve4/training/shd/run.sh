#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results=${1:?usage: bash run.sh RESULTS [SCRATCH]}
scratch=${2:-/tmp/shd-benchmark}
mkdir -p "$results" "$scratch/build" "$scratch/data"
results=$(cd -- "$results" && pwd)
scratch=$(cd -- "$scratch" && pwd)
data_dir=$(cd -- "${SHD_PREPARED_DIR:-$scratch/data}" && pwd)
exec > >(tee "$results/runner.log") 2>&1

export LC_ALL=C
export PATH="$HOME/.cargo/bin:$PATH"
epochs=${SHD_EPOCHS:-12}
batch=${SHD_BATCH:-64}
learning_rate=${SHD_LR:-0.001}
hidden=${SHD_HIDDEN:-640}
read -r -a seeds <<< "${SHD_SEEDS:-1}"
read -r -a models <<< "${SHD_MODELS:-hybrid random feedforward}"

nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv \
    | tee "$results/devices.csv"
architecture=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1s/\.//p')
nvcc --version
if ! command -v rustc >/dev/null; then
    curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs -o "$scratch/rustup.sh"
    sh "$scratch/rustup.sh" -y --profile minimal
fi
rustc --version

if [[ -z ${SHD_PREPARED_DIR:-} ]] && ! command -v h5c++ >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq libhdf5-dev
fi

(
    cd "$source_dir"
    sha256sum prepare_shd.cpp shd_graph.hpp shd_cuda.cu shd_cuda.hpp shd_train.rs run.sh
) > "$results/source.sha256"

prepare_data() {
    local split=$1 checksum=$2
    local stem="$scratch/data/shd_$split"
    if [[ ! -f "$stem.h5.gz" ]] || ! printf '%s  %s\n' "$checksum" "$stem.h5.gz" | md5sum -c --status; then
        curl -fL --retry 3 --max-time 300 -sS \
            "https://zenkelab.org/datasets/shd/shd_$split.h5.gz" -o "$stem.h5.gz.part"
        printf '%s  %s\n' "$checksum" "$stem.h5.gz.part" | md5sum -c
        mv -- "$stem.h5.gz.part" "$stem.h5.gz"
    fi
    gzip -dc "$stem.h5.gz" > "$stem.h5"
    "$scratch/build/prepare_shd" "$split" "$stem.h5" "$stem.bin" \
        | tee "$results/${split}_data.txt"
    sha256sum "$stem.h5.gz" "$stem.bin" > "$results/${split}_data.sha256"
}

if [[ -z ${SHD_PREPARED_DIR:-} ]]; then
    (
        cd "$scratch/build"
        h5c++ -std=c++17 -O3 -Wall -Wextra "$source_dir/prepare_shd.cpp" -o prepare_shd
        prepare_data train d47c9825dee33347913e8ce0f2be08b0 &
        train_pid=$!
        prepare_data test 3062a80ec0c5719404d5b02e166543b1 &
        test_pid=$!
        wait "$train_pid"
        wait "$test_pid"
    ) &
    prepare_pid=$!
else
    printf '%s  %s\n' \
        45ca9d7be149f88c3750481c5b7ccc192089c8331c4a68d114107d18a28c3abc "$data_dir/shd_train.bin" \
        14f89553f7a479da86912145502d01d7f9194fb2e2da99541fdba4c3384f7f46 "$data_dir/shd_test.bin" \
        > "$results/prepared_data.sha256"
    sha256sum -c "$results/prepared_data.sha256"
fi

nvcc -std=c++17 -O3 -arch="sm_$architecture" -Xcompiler=-fPIC -shared \
    "$source_dir/shd_cuda.cu" -lcublas -o "$scratch/build/libshd_cuda.so"
rustc --edition 2021 -O -D warnings "$source_dir/shd_train.rs" \
    -L "native=$scratch/build" -l dylib=shd_cuda '-C' 'link-arg=-Wl,-rpath,$ORIGIN' \
    -o "$scratch/build/shd_train"
if [[ -n ${prepare_pid:-} ]]; then
    wait "$prepare_pid"
fi

device_count=$(( $(wc -l < "$results/devices.csv") - 1 ))
device_count=${SHD_GPUS:-$device_count}
if (( device_count < 1 )); then
    echo 'No CUDA devices selected' >&2
    exit 1
fi

run_worker() {
    local device=$1 ordinal=0 seed model out
    export CUDA_VISIBLE_DEVICES=$device
    for seed in "${seeds[@]}"; do
        for model in "${models[@]}"; do
            if (( ordinal % device_count == device )); then
                out="$results/seed${seed}_${model}"
                mkdir -p "$out"
                printf 'start model=%s seed=%s device=%s utc=%s\n' "$model" "$seed" "$device" "$(date -u +%FT%TZ)"
                "$scratch/build/shd_train" --model "$model" --train "$data_dir/shd_train.bin" \
                    --test "$data_dir/shd_test.bin" --out "$out" --epochs "$epochs" \
                    --batch "$batch" --lr "$learning_rate" --seed "$seed" --hidden "$hidden" \
                    | tee "$out/stdout.log"
            fi
            ordinal=$((ordinal + 1))
        done
    done
}

workers=()
for ((device=0; device<device_count; device++)); do
    run_worker "$device" &
    workers+=("$!")
done
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
exit "$status"
