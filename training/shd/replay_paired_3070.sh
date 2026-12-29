#!/usr/bin/env bash
# Cross-device replay. Put the four trained weights and train.users in their
# original output folders under results/events/paired_4090 (or set SOURCE).
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=86
export FITS_READOUT_LR_SCALE=1
source_dir=${SOURCE:-results/events/paired_4090}
dest=${DEST:-replay3070}
mkdir -p "$dest" "$dest/data"
prepare() (
    cd "$dest/data"
    fetch() {
        if [[ ! -s $1.gz ]]; then
            curl -fsSL --retry 3 --retry-all-errors --connect-timeout 12 --max-time 350 "$2" -o "$1.gz.part"
            echo "$3  $1.gz.part"|md5sum -c -
            mv "$1.gz.part" "$1.gz"
        fi
    }
    fetch speech https://zenkelab.org/datasets/shd/shd_test.h5.gz 3062a80ec0c5719404d5b02e166543b1 & a=$!
    fetch gesture https://ndownloader.figshare.com/files/38020584 56070e45dadaa85fff82e0fbfbc06de5 & b=$!
    wait "$a";wait "$b"
)
if [[ ${1:-} == download ]];then prepare;exit;fi
nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv >"$dest/host.txt"
nvcc --version >>"$dest/host.txt"
rustc --version >>"$dest/host.txt"
lscpu | grep 'Model name' >>"$dest/host.txt"
nvcc -arch=sm_86 training/shd/event_gpu.cu -o "$dest/device"
"$dest/device" >>"$dest/host.txt"
if [[ ! -s "$dest/data/gesture/test.bin" ]];then
    mkdir -p "$dest/data/gesture"
    tar xzf "$dest/data/gesture.gz" -C "$dest/data/gesture"
    cp "$source_dir/gesture/out/train.users" "$dest/data/gesture/"
    c++ -std=c++17 -O3 training/shd/prepare_gesture.cpp -o "$dest/vision"
    "$dest/vision" "$dest/data/gesture" test >"$dest/gesture-data.log"
    cmp "$source_dir/gesture/out/test.tsv" "$dest/data/gesture/test.tsv"
fi
if [[ ! -s "$dest/data/speech/test.bin" ]];then
    mkdir -p "$dest/data/speech"
    gzip -dc "$dest/data/speech.gz" >"$dest/data/speech/test.h5"
    h5c++ -std=c++17 -O3 training/shd/prepare_shd.cpp -o "$dest/audio"
    "$dest/audio" test "$dest/data/speech/test.h5" "$dest/data/speech/test.bin" 140 >"$dest/speech-data.log"
fi
for task in speech gesture;do
    d="$dest/$task"
    mkdir -p "$d"
    if [[ $task == speech ]];then export SNN_OUTPUT_CLASSES=20;else export SNN_OUTPUT_CLASSES=11;fi
    if ! test -s "$d/native/shd_train_full"; then
        if [[ $task == speech ]];then
            bash training/shd/build_full.sh "$d/native" beam-prepare >"$d/build.log" 2>&1
        else
            mkdir -p "$d/native"
            cp "$dest/speech/native/"{native_plan,native_relay,full_inference,full_forward}.o "$d/native/"
            cp "$dest/speech/native/"region_*device.cuh "$d/native/"
        fi
        bash training/shd/build_full.sh "$d/native" >"$d/link.log" 2>&1
    fi
    if ! test -s "$d/fits/shd_train";then
        bash training/shd/fits_build.sh "$d/fits" >"$d/fits-build.log" 2>&1
    fi
    for b in native fits;do
        if [[ $b == native ]]; then
            runner="$d/native/shd_train_full";model=full-adaptive;width=1059840
        else
            runner="$d/fits/shd_train";model=full;width=7168
        fi
        if ! test -s "$d/$b-test/benchmark.csv"; then
            "$runner" --model "$model" --seed 1 --hidden "$width" --test "$dest/data/$task/test.bin" \
                --benchmark-checkpoint "$source_dir/$task/out/$b/weights.f32le" --benchmark-warmup 32 \
                --out "$d/$b-test" >"$d/$b-test.log" 2>&1
        fi
        tail -1 "$d/$b-test/benchmark.csv"
    done
done
tar czf replay3070.tgz -C "$dest" host.txt gesture-data.log speech-data.log speech/native-test speech/fits-test gesture/native-test gesture/fits-test speech/native-test.log gesture/native-test.log speech/fits-test.log gesture/fits-test.log
