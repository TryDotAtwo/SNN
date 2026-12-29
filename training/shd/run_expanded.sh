#!/usr/bin/env bash
# Paired within task. Run from a clean project root on an idle 3070.
set -euo pipefail
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
root=$PWD
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=86
export FITS_READOUT_LR_SCALE=1
source training/shd/event_prepare.sh
compile() (
    mkdir -p "$d/bin/native"
    if ! test -s "$d/bin/native/shd_train_full"; then
        cp obj/{native_plan,native_relay,full_inference,full_forward}.o obj/region_*device.cuh "$d/bin/native/"
        bash training/shd/build_full.sh "$d/bin/native" >"$d/out/native-build.log" 2>&1
    fi
    for k in fits lif alif lif1;do
        case "$k" in fits) kind=0;; lif|lif1) kind=1;; alif) kind=2;; esac
        if ! test -s "$d/bin/$k/shd_train";then
            if [[ $k == lif1 ]];then export FITS_NEURONS=$single_width FITS_FIRST_WIDTH=0 FITS_TILE_WIDTH=$single_width;fi
            EVENT_CELL_KIND=$kind bash training/shd/fits_build.sh "$d/bin/$k" >"$d/out/$k-build.log" 2>&1
        fi
    done
)
# Archive any previous experiment first. Reuse existing artifacts only
# in the same experiment with the same training protocol and cell settings.
mkdir -p out
if ! test -s out/host.txt;then
    nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv >out/host.txt
    nvcc --version >>out/host.txt
    rustc --version >>out/host.txt
    lscpu | grep "Model name" >>out/host.txt
    nvcc -arch=sm_86 training/shd/event_gpu.cu -o out/device
    out/device >>out/host.txt
fi
if [[ $1 == paired ]]; then
    tasks="speech gesture"
    if ! test -s results/events/paired_4090/gesture/out/train.users;then tar xf ../event-weights.tgz;fi
else tasks="$1";fi
if ! test -s obj/full_inference.o;then bash training/shd/build_full.sh obj beam-prepare >out/build.log 2>&1;fi
for task in $tasks;do
    d=panel/$task
    mkdir -p "$d/out"
    cp out/host.txt "$d/out/"
    case "$task" in
        speech) export SNN_OUTPUT_CLASSES=20; epochs=12 ;;
        gesture) export SNN_OUTPUT_CLASSES=11; epochs=20 ;;
        har) export SNN_OUTPUT_CLASSES=6 SNN_VALID_IDS="$d/data/valid.ids"; epochs=4 ;;
        ntid) export SNN_OUTPUT_CLASSES=11; epochs=10 ;;
        nmnist) export SNN_OUTPUT_CLASSES=10; epochs=6 ;;
        *) exit 2 ;;
    esac
    single_width=23424; if [[ $task == speech ]];then single_width=22656;fi
    if [[ $task == har ]];then single_width=23808;fi
    echo "$task prepare $(date -u)"
    if ! test -s "$d/data/test.bin";then
        case "$task" in
          har) mkdir -p "$d/data" ;;
          speech|gesture|ntid|nmnist) bash training/shd/event_download.sh "$task" ;;
        esac
    fi
    compile & compiler=$!
    if ! test -s "$d/data/test.bin";then prepare >"$d/out/prepare.log" 2>&1;fi
    for f in "$d/data/"*.tsv;do if test -s "$f";then cp "$f" "$d/out/";fi;done
    if [[ $task == har ]];then cp "$d/data/valid.ids" "$d/out/";fi
    wait "$compiler"
    for k in native fits lif alif lif1;do
        echo "$task $k $(date -u)"
        if [[ $k == native ]];then runner="$d/bin/$k/shd_train_full";model=full-adaptive;width=1059840
        else runner="$d/bin/$k/shd_train";model=full;width=7168;fi
        if [[ $k == lif1 ]];then width=$single_width;fi
        base=("$runner" --model "$model" --seed 1 --hidden "$width")
        if [[ $1 == paired && ( $k == fits || $k == native ) ]]; then
            source_dir="results/events/paired_4090/$task/out/$k"
        else
            source_dir="$d/out/$k"
            if ! test -s "$source_dir/summary.txt";then
                "${base[@]}" --train "$d/data/train.bin" --batch 16 --lr 0.0003 --epochs "$epochs" \
                    --out "$source_dir" >"$d/out/$k.log" 2>&1
            fi
        fi
        if ! test -s "$d/out/$k-test/benchmark.csv"; then
            SNN_REPORT_SPIKES=1 "${base[@]}" --test "$d/data/test.bin" \
                --benchmark-checkpoint "$source_dir/weights.f32le" --benchmark-warmup 32 \
                --out "$d/out/$k-test" >"$d/out/$k-test.log" 2>&1
        fi
        tail -1 "$d/out/$k-test/benchmark.csv"
        tail -1 "$d/out/$k-test/activity.csv"
    done
    tar czf "$task-expanded.tgz" -C "$d" out
done
