#!/usr/bin/env bash
set -euo pipefail
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS -DSHD_WINDOW_HEAD -DSHD_RECALL -DSHD_MAST"
mkdir -p mast/{obj,out}
cp study/obj/{full_forward,full_backward,full_transport,native_plan,native_relay,full_inference}.o mast/obj/
bash training/shd/build_full.sh mast/obj chaos >mast/build.log 2>&1
cd mast
SMALL_MAST=1 obj/chaos
if [[ -z ${LOAD_MAST:-} ]];then TRAIN_JOINT=1 obj/chaos 312;fi
obj/chaos 312
echo finished
