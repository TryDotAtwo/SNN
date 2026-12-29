#!/usr/bin/env bash
set -euo pipefail
root=$PWD
tag=$1
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS -DSHD_WINDOW_HEAD -DSHD_RECALL"
mkdir -p recall/obj
cp study/obj/{full_forward,full_backward,full_transport,native_plan,native_relay,full_inference}.o recall/obj/
bash training/shd/build_full.sh recall/obj chaos >recall/build.log 2>&1
for arm in full quarter half;do (
 echo "$arm $(date)"
 mkdir -p recall/$arm/out
 cd recall/$arm
 unset ACTIVE_DIV REMOTE_X4 SHD_LOCAL_CREDIT
 case "$arm" in
 quarter) export ACTIVE_DIV=4;;
 half) export ACTIVE_DIV=2;;
 esac
 TRAIN_JOINT=1 ../obj/chaos "$tag"
 FIT_PACKED=1 ../obj/chaos "$tag"
);done
echo finished
