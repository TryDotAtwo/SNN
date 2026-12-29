#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-stream
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
export SHD_INFERENCE_SCHEDULE=packed
mkdir -p source build results
sha256sum -c inputs/source.SHA256
tar -xzf inputs/source.tar.gz -C source
bash source/training/shd/build_full.sh build prepare >results/build-prepare.log 2>&1
bash source/training/shd/build_full.sh build >results/build-link.log 2>&1
nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
nvcc --version >results/nvcc-version.txt
touch build.ready

previous=/root/snn-shd-adaptive
trainer=build/shd_train_full
common=(--model full-adaptive-stream --seed 1 --train "$previous/data/train.bin" --batch 16 --lr 0.0001
        --init-checkpoint "$previous/inputs/weights.f32le")
"$trainer" "${common[@]}" --epochs 1 --pilot-samples 32 --out results/pilot >results/pilot.log 2>&1
touch pilot.ready
"$trainer" "${common[@]}" --epochs 6 --out results/stream >results/stream.log 2>&1
touch training.ready
"$trainer" --model full-adaptive-stream --seed 1 --test "$previous/data/test.bin" \
    --benchmark-checkpoint results/stream/weights.f32le --benchmark-warmup 32 \
    --benchmark-samples 2264 --out results/official >results/official.log 2>&1
sha256sum results/stream/weights.f32le >results/checkpoint.SHA256
tar -czf stream-results.tar.gz results
sha256sum stream-results.tar.gz >stream-results.SHA256
touch run.ready
