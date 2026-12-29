#!/usr/bin/env bash
# Run at the root of an isolated experiment copy, one size group per card.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
mkdir -p out
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv >out/device.txt
if [[ ! -f ready ]];then
 NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE bash training/shd/build_full.sh obj beam-prepare >prepare.log 2>&1
 touch ready
fi
bash training/shd/build_full.sh obj chaos >build.log 2>&1
date -u
obj/chaos "$@"
tar czf data.tgz out/*.csv out/*.curve out/device.txt
tar czf trained.tgz out/*.bin
date -u
