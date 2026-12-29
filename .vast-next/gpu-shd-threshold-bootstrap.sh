#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-threshold
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

mkdir -p source build data raw results
printf '%s\n' \
    '92e803fd1507366cd124f146ff07697fd0fef79af79a096f3cc7ddcf6ddde474  shd-threshold-source.tar.gz' \
    'fab0a85522957b8bc2367c6dca191fe699a3f22a09a2a4097e4dee2f6d479833  fixed-baseline.f32le' | sha256sum -c -
tar -xzf shd-threshold-source.tar.gz -C source

if ! command -v rustc >/dev/null || ! command -v h5c++ >/dev/null; then
    apt-get -o DPkg::Lock::Timeout=60 update
    DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=60 install --no-install-recommends -y rustc libhdf5-dev
fi

download_split() {
    local split=$1 expected=$2 file="raw/shd_$1.h5.gz"
    if [[ ! -e "$file" ]]; then
        curl --fail --silent --show-error --location --retry 4 --retry-delay 1 --max-time 180 \
            "https://zenkelab.org/datasets/shd/shd_$split.h5.gz" -o "$file.pending"
        printf '%s  %s\n' "$expected" "$file.pending" | md5sum -c -
        mv -- "$file.pending" "$file"
    fi
    printf '%s  %s\n' "$expected" "$file" | md5sum -c -
    gzip -dc "$file" >"raw/shd_$split.h5"
}
download_split train d47c9825dee33347913e8ce0f2be08b0 >results/data-train.log 2>&1 &
train_transfer=$!
download_split test 3062a80ec0c5719404d5b02e166543b1 >results/data-test.log 2>&1 &
test_transfer=$!

export SHD_INFERENCE_SCHEDULE=packed
bash source/training/shd/build_full.sh build prepare >results/build-prepare.log 2>&1
bash source/training/shd/build_full.sh build >results/build-link.log 2>&1
nvcc -O3 -std=c++17 -arch=sm_86 -Isource -Isource/training/shd \
    source/training/shd/verify_full_inference.cu -Lbuild -lshd_cuda \
    -o build/verify_full_inference >results/build-parity.log 2>&1
cuobjdump --dump-resource-usage build/full_inference.o >results/inference-resources.txt
cuobjdump --dump-sass build/full_inference.o >results/inference.sass

wait "$train_transfer"
wait "$test_transfer"
build/prepare_shd train raw/shd_train.h5 data/train.bin 140 >>results/data-train.log
build/prepare_shd test raw/shd_test.h5 data/test.bin 140 >>results/data-test.log
printf '%s\n' \
    '35cd63a0252bc5d42f296f4b9d1b56776ea6b7a3b7539997f1c411b7fbe17123  data/train.bin' \
    '1fdf7a2777ceb82b0b6e00b36cd757fd3a3681dae94eaf1d7eeebe38070f5739  data/test.bin' | sha256sum -c -
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
if [[ "${SHD_VERIFY_THRESHOLD_GRADIENT:-0}" == 1 ]]; then
    nvcc -O3 -std=c++17 -arch=sm_86 -Isource -Isource/training/shd \
        source/training/shd/verify_full_threshold.cu source/training/shd/full_backward.cu \
        -o build/verify_full_threshold >results/build-gradient.log 2>&1
    build/verify_full_threshold >results/gradient-parity.log 2>&1
fi
if [[ "${SHD_VERIFY_THRESHOLD_SYNTHETIC:-0}" == 1 ]]; then
    build/verify_full_inference >results/inference-parity.log 2>&1
fi
touch bootstrap.ready
