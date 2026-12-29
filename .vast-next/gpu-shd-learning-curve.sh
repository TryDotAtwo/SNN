#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-threshold

mode=${1:?Pass the threshold mode: shared or module}
seed=${2:?Pass the seed}
epochs=${3:?Pass the epoch cap}
case "$mode" in shared|module) ;; *) exit 2 ;; esac
[[ "$seed" =~ ^[0-9]+$ && "$epochs" =~ ^[1-9][0-9]*$ ]]
test -e bootstrap.ready
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"

name="learning-curve-s$seed-$mode-e$epochs"
dest="results/$name"
mkdir -p results
test ! -e "$dest"
nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >"$dest.device.csv"
sha256sum data/train.bin data/test.bin build/shd_train_full >"$dest.inputs.SHA256"

build/shd_train_full --model "full-threshold-$mode" --seed "$seed" \
    --train data/train.bin --batch 16 --epochs "$epochs" --lr 0.0001 --out "$dest" >"$dest.log" 2>&1

# Select the checkpoint in training by validation, then evaluate it once with the deployed CUDA path.
checkpoint="$dest/weights.f32le"
test -s "$checkpoint"
sha256sum "$checkpoint" >"$dest.checkpoint.SHA256"
storage=()
if [[ "$mode" == module ]]; then storage=(--threshold-storage constant); fi
build/shd_train_full --model "full-threshold-$mode" --seed "$seed" --test data/test.bin \
    --benchmark-checkpoint "$checkpoint" --benchmark-warmup 32 --benchmark-samples 2264 \
    "${storage[@]}" --out "$dest-inference" >"$dest-inference.log" 2>&1

tar -czf "$name.tar.gz" "$dest" "$dest.log" "$dest.device.csv" "$dest.inputs.SHA256" \
    "$dest.checkpoint.SHA256" "$dest-inference" "$dest-inference.log"
sha256sum "$name.tar.gz" >"$name.tar.gz.SHA256"
touch "$dest.ready"
