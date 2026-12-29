#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64 SHD_SPIKE_IO=1
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_SPIKE_IO"
if [[ ${SHD_EPISODES:-0} == 1 ]];then
 export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_EPISODES"
 export USE_IO_HEAD=1
 if [[ ${SHD_PREPACK_IO:-0} == 1 ]];then
  export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PREPACK_IO"
 fi
 if [[ ${SHD_ROI_BITS:-0} == 1 ]];then
  export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_ROI_BITS"
 fi
else
 unset SHD_EPISODES
fi
if [[ -f fastobj/full_forward.o ]];then
 bash training/shd/build_full.sh fastobj inference >fastbuild.log 2>&1
else
 bash training/shd/build_full.sh fastobj beam-prepare >fastbuild.log 2>&1
fi
bash training/shd/build_full.sh fastobj chaos >>fastbuild.log 2>&1
fastobj/chaos "$@"
