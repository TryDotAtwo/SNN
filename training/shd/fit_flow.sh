#!/usr/bin/env bash
# Use the exact episode kernel already built for each arm.
set -euo pipefail
root=$PWD
unset USE_IO_HEAD CALIBRATE_IO
tag=$1
shift
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
for dir in "$@";do (
 cd "$dir"
 arm=$(basename "$PWD")
 export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
 case $arm in
 old|uniform) ;;
 ports|context|window) export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PORTS" ;;
 *) exit 2 ;;
 esac
 if [[ $arm == context ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_CONTEXT"; fi
 if [[ $arm == window ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_WINDOW_HEAD"; fi
 echo "$arm $(date)"
 bash "$root/training/shd/build_full.sh" obj chaos >fitbuild.log 2>&1
 FIT_PACKED=1 obj/chaos "$tag" | tee fitted.log
);done
echo finished
