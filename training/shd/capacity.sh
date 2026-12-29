#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export SHD_SPIKE_IO=1 SHD_ARCH_STREAM=1 SHD_CARRY_STREAM=1 SHD_EPISODES=1 SHD_PREPACK_IO=1 SHD_STATE_BITS=1 SHD_CAPACITY=1
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ARCH_STREAM -DSHD_CAPACITY"
unset SHD_ROI_BITS SHD_INPUT_STRIPES
d=capobj
if [[ ! -d $d ]];then cp -r streamobj "$d";fi
bash training/shd/build_full.sh "$d" inference >capacity.build 2>&1
bash training/shd/build_full.sh "$d" chaos >>capacity.build 2>&1
"$d/chaos" "$@"
