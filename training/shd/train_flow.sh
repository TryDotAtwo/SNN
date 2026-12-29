#!/usr/bin/env bash
set -euo pipefail
root=$PWD
unset SHD_PORTS SHD_SPIKE_IO SHD_EPISODES SHD_ROI_BITS SHD_LOCAL_CREDIT FIT_PACKED USE_IO_HEAD CALIBRATE_IO
tag=$1
shift
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
for arm in "$@"; do (
 echo "$arm $(date)"
 mkdir -p "flow/$arm"/{obj,out}
 cd "flow/$arm"
 build="$root/training/shd/build_full.sh"
 if [[ ! -s "$root/jointobj/full_forward.o" ]]; then
  NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO" \
   bash "$build" "$root/jointobj" beam-prepare >prepare.log 2>&1
 fi
 # The adjoint ABI differs from legacy builds.
 export SHD_REBUILD_BACKWARD=1
 cp "$root"/jointobj/{full_forward,full_transport,native_plan,native_relay,full_inference}.o obj/
 export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW"
 case $arm in
 old) export SHD_LOCAL_CREDIT=1 ;;
 uniform) ;;
 ports|context|window) export SHD_PORTS=1; export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PORTS" ;;
 *) exit 2 ;;
 esac
 if [[ $arm == window ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_WINDOW_HEAD"; fi
 if [[ $arm == context ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_CONTEXT"; fi
 bash "$build" obj chaos >build.log 2>&1
 CHECK_FLOW=1 obj/chaos "$tag" | tee train.log
 export SHD_EPISODES=1 SHD_ALIGNED_START=1 SHD_ROI_BITS=1 SHD_EPISODE_INPUT=1 SHD_SPIKE_IO=1
 export SHD_STATE_BITS=1 SHD_PREPACK_IO=1 SHD_IO_REGISTERS=128
 export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
 bash "$build" obj inference >>build.log 2>&1
 bash "$build" obj chaos >>build.log 2>&1
 obj/chaos "$tag" | tee fast.log
); done
echo finished
