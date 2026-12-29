#!/usr/bin/env bash
set -euo pipefail
root=$PWD
tag=$1
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
mkdir -p study/obj
cp flow/ports/obj/{full_forward,full_transport,native_plan,native_relay,full_inference}.o study/obj/
export SHD_REBUILD_BACKWARD=1
bash training/shd/build_full.sh study/obj chaos >study/build.log 2>&1
(cd flow/ports;POSITION_TEST=1 USE_IO_HEAD=1 "$root"/study/obj/chaos "$tag")
for arm in quarter half boost;do (
 echo "$arm $(date)"
 mkdir -p study/$arm/out
 cd study/$arm
 case "$arm" in
 quarter) export ACTIVE_DIV=4;;
 half) export ACTIVE_DIV=2;;
 boost) export REMOTE_X4=1;;
 esac
 CHECK_FLOW=1 TRAIN_JOINT=1 ../obj/chaos "$tag"
 FIT_PACKED=1 ../obj/chaos "$tag"
);done
echo finished
