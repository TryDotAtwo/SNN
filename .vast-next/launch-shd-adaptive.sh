#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-adaptive
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=packed
mkdir -p source data build results

download() {
    local split=$1 digest=$2 archive="inputs/shd_${1}.h5.gz"
    if [[ ! -s "$archive" ]]; then
        curl -fsSL --retry 4 --max-time 180 \
            "https://zenkelab.org/datasets/shd/shd_$split.h5.gz" -o "$archive.pending"
        printf '%s  %s\n' "$digest" "$archive.pending" | md5sum -c -
        mv "$archive.pending" "$archive"
    fi
    gzip -dc "$archive" >"data/$split.h5"
}

case ${1:-} in
setup)
    download train d47c9825dee33347913e8ce0f2be08b0 >results/download-train.log 2>&1 &
    train_download=$!
    download test 3062a80ec0c5719404d5b02e166543b1 >results/download-test.log 2>&1 &
    test_download=$!
    if ! command -v h5c++ >/dev/null; then
        (apt-get -o DPkg::Lock::Timeout=60 update
         DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=60 install --no-install-recommends -y libhdf5-dev) >results/apt.log 2>&1 &
        hdf5_install=$!
    fi
    if [[ $(rustc --version 2>/dev/null || true) != 'rustc 1.91.1 ('* ]]; then
        curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs | \
            timeout 240 sh -s -- -y --profile minimal --default-toolchain 1.91.1
    fi
    rustc --version >results/rust-version.txt
    if [[ -n ${hdf5_install:-} ]]; then wait "$hdf5_install"; fi
    touch toolchain.ready
    wait "$train_download"
    wait "$test_download"
    touch setup.ready
    ;;
run)
    until [[ -e toolchain.ready ]]; do sleep 3; done
    sha256sum -c inputs/runtime-inputs.SHA256
    tar -xzf inputs/source.tar.gz -C source
    bash source/training/shd/build_full.sh build prepare >results/build-prepare.log 2>&1
    bash source/training/shd/build_full.sh build >results/build-link.log 2>&1
    nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
    nvcc --version >results/nvcc-version.txt
    until [[ -e setup.ready ]]; do sleep 3; done
    build/prepare_shd train data/train.h5 data/train.bin 140 >results/data-train.log
    build/prepare_shd test data/test.h5 data/test.bin 140 >results/data-test.log
    printf '%s\n' \
        '35cd63a0252bc5d42f296f4b9d1b56776ea6b7a3b7539997f1c411b7fbe17123  data/train.bin' \
        '1fdf7a2777ceb82b0b6e00b36cd757fd3a3681dae94eaf1d7eeebe38070f5739  data/test.bin' | sha256sum -c -
    touch build.ready
    common=(--model full-adaptive --seed 1 --train data/train.bin --batch 16 --lr 0.0001
            --init-checkpoint inputs/weights.f32le)
    build/shd_train_full "${common[@]}" --epochs 1 --pilot-samples 64 --out results/pilot >results/pilot.log 2>&1
    touch pilot.ready
    build/shd_train_full "${common[@]}" --epochs 20 --out results/adaptive >results/adaptive.log 2>&1
    touch training.ready
    build/shd_train_full --model full-adaptive --seed 1 --test data/test.bin \
        --benchmark-checkpoint results/adaptive/weights.f32le --benchmark-warmup 32 \
        --benchmark-samples 2264 --out results/official >results/official.log 2>&1
    sha256sum results/adaptive/weights.f32le >results/checkpoint.SHA256
    tar -czf adaptive-results.tar.gz results
    sha256sum adaptive-results.tar.gz >adaptive-results.SHA256
    touch run.ready
    ;;
*) exit 2 ;;
esac
