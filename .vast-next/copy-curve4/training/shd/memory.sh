#!/usr/bin/env bash
set -euo pipefail
task=$1
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_INFERENCE_SCHEDULE=packed SNN_OUTPUT_CLASSES=4
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=89 FITS_READOUT_LR_SCALE=1
mkdir -p out
if [[ ! -x native/shd_train_full ]];then
    (bash training/shd/build_full.sh native beam-prepare && bash training/shd/build_full.sh native) >out/native-build.log 2>&1 & compile=$!
else compile="";fi
rustc --edition=2021 -O training/shd/memory.rs -o gen
./gen "$task"
for k in fits alif lif;do
    case "$k" in fits) kind=0;;alif) kind=2;;lif) kind=1;;esac
    if [[ ! -x $k/shd_train ]]; then EVENT_CELL_KIND=$kind bash training/shd/fits_build.sh "$k" >out/$k-build.log 2>&1; fi
done
for k in fits alif lif native;do
    if [[ $k == native ]];then
        if [[ -n "$compile" ]];then wait "$compile";fi
        base=(native/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
    else base=("$k/shd_train" --model full --hidden 7168 --seed 1);fi
    if [[ ! -s out/$k/summary.txt ]];then
        "${base[@]}" --train data/train.bin --batch 16 --lr 0.0003 --epochs 8 --out "out/$k" >"out/$k.log" 2>&1
    fi
done
for k in fits alif lif native;do
    if [[ $k == native ]];then base=(native/shd_train_full --model full-adaptive --hidden 1059840 --seed 1)
    else base=("$k/shd_train" --model full --hidden 7168 --seed 1);fi
    for split in test near far; do
        if [[ ! -f data/$split.bin ]];then continue; fi
        SNN_REPORT_SPIKES=1 "${base[@]}" --test data/$split.bin --benchmark-checkpoint "out/$k/weights.f32le" --benchmark-warmup 32 --out "out/$k-$split" >"out/$k-$split.log" 2>&1
        tail -1 out/$k-$split/benchmark.csv
    done
done
tar czf metrics.tgz --exclude="*.f32le" out
tar czf weights.tgz out/*/*.f32le
date -u
