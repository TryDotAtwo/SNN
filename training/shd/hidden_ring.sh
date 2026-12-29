#!/usr/bin/env bash
# Run in a separate copy from the original uniform-ring experiment.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING"
mkdir -p out
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv >out/device.txt
if [[ ! -f hidden-ready ]];then
 bash training/shd/build_full.sh hiddenobj beam-prepare >prepare.log 2>&1
 touch hidden-ready
fi
bash training/shd/build_full.sh hiddenobj chaos >build.log 2>&1
date -u
hiddenobj/chaos "$@"
tar czf data.tgz out/*.csv out/*.curve out/device.txt
tar czf trained.tgz out/*.bin
date -u
