#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO"
mkdir -p out
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv >out/device.txt
if [[ ! -s jointobj/full_forward.o ]]; then bash training/shd/build_full.sh jointobj beam-prepare; fi
touch training/shd/full_backward.cu
bash training/shd/build_full.sh jointobj chaos >build.log 2>&1
jointobj/chaos "$@"
tar czf trained.tgz out/joint*.bin
