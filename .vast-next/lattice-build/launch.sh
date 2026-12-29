#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-lattice
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

mkdir -p source build-folded build-packed results
sha256sum -c inputs/source.SHA256
tar -xzf inputs/source.tar.gz -C source
builder=source/training/shd/build_full.sh
SHD_INFERENCE_SCHEDULE=folded bash "$builder" build-folded prepare >results/build-folded.log 2>&1
SHD_INFERENCE_SCHEDULE=folded bash "$builder" build-folded >results/link-folded.log 2>&1
SHD_INFERENCE_SCHEDULE=packed bash "$builder" build-packed inference >results/build-packed.log 2>&1
for object in full_forward native_plan native_relay; do
    ln -sf "../build-folded/$object.o" "build-packed/$object.o"
done
SHD_INFERENCE_SCHEDULE=packed bash "$builder" build-packed >results/link-packed.log 2>&1
nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
nvcc --version >results/nvcc-version.txt
touch build.ready

run() {
    local schedule=$1
    shift
    LD_LIBRARY_PATH="$PWD/build-$schedule:${LD_LIBRARY_PATH:-}" "build-$schedule/shd_train_full" "$@"
}

data=/root/snn-shd-adaptive/data
initial=/root/snn-shd-stream/results/stream/weights.f32le
common=(--model full-adaptive-stream-lattice --seed 1 --train "$data/train.bin" --batch 16 --lr 0.0001
        --init-checkpoint "$initial")
run folded "${common[@]}" --epochs 1 --pilot-samples 32 --out results/pilot >results/pilot.log 2>&1
touch pilot.ready
run folded "${common[@]}" --epochs 6 --out results/lattice >results/lattice.log 2>&1
touch training.ready

args=(--model full-adaptive-stream-lattice --seed 1 --test "$data/test.bin"
      --benchmark-checkpoint results/lattice/weights.f32le --benchmark-warmup 32 --benchmark-samples 2264)
for schedule in folded packed; do
    run "$schedule" "${args[@]}" --out "results/official-$schedule" >"results/official-$schedule.log" 2>&1
done

sha256sum results/lattice/weights.f32le >results/checkpoint.SHA256
tar -czf lattice-results.tar.gz results
sha256sum lattice-results.tar.gz >lattice-results.SHA256
touch run.ready
