#!/usr/bin/env bash
# Run all multipliers for a task consecutively on an idle desktop RTX 3070.
set -euo pipefail
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed
root=$PWD
source training/shd/event_prepare.sh
mkdir -p out scale
if ! test -s out/host.txt;then
  nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv >out/host.txt
  nvcc --version >>out/host.txt
  rustc --version >>out/host.txt
  lscpu | grep "Model name" >>out/host.txt
  nvcc -arch=sm_86 training/shd/event_gpu.cu -o out/device
  out/device >>out/host.txt
fi
if ! test -s obj/full_inference.o;then bash training/shd/build_full.sh obj beam-prepare >out/build.log 2>&1;fi
for task in "$@";do
    d=panel/$task
    dest=scale/$task
    mkdir -p "$d/data" "$dest"
    cp out/host.txt "$dest/"
    unset SNN_VALID_IDS
    prev=results/events/expanded/$task/out
    case "$task" in
        speech) export SNN_OUTPUT_CLASSES=20;prev=results/events/paired_4090/$task/out ;;
        gesture) export SNN_OUTPUT_CLASSES=11;prev=results/events/paired_4090/$task/out ;;
        har) export SNN_OUTPUT_CLASSES=6 SNN_VALID_IDS="$d/data/valid.ids" ;;
        ntid) export SNN_OUTPUT_CLASSES=11 ;;
        nmnist) export SNN_OUTPUT_CLASSES=10 ;;
        *) exit 2 ;;
    esac
    checkpoint="$prev/native/weights.f32le"
    test -s "$checkpoint"
    echo "$task prepare $(date -u)"
    if [[ ! -s "$d/data/test.bin" && $task != har ]];then
        bash training/shd/event_download.sh "$task"
    fi
    (
        mkdir -p "$d/bin/scale"
        cp obj/{native_plan,native_relay,full_inference,full_forward}.o obj/region_*device.cuh "$d/bin/scale/"
        bash training/shd/build_full.sh "$d/bin/scale"
    ) >"$dest/build.log" 2>&1 & compiler=$!
    if ! test -s "$d/data/test.bin";then prepare >"$dest/prepare.log" 2>&1;fi
    case "$task" in
        gesture|ntid|nmnist)
            cmp "$d/data/train.tsv" "$prev/train.tsv"
            cmp "$d/data/test.tsv" "$prev/test.tsv" ;;
        har) cmp "$d/data/valid.ids" "$prev/valid.ids" ;;
    esac
    wait "$compiler"
    echo "$task scale $(date -u)"
    SNN_GAIN_TRAIN="$d/data/train.bin" "$d/bin/scale/shd_train_full" --model full-adaptive --seed 1 \
        --hidden 1059840 --test "$d/data/test.bin" --benchmark-checkpoint "$checkpoint" \
        --benchmark-warmup 32 --out "$dest" >"$dest/run.log" 2>&1
    tail -1 "$dest/p100/benchmark.csv"
    echo "$task selected $(cat "$dest/selected_percent.txt")"
    tar czf "$task-scale.tgz" -C scale "$task"
done
