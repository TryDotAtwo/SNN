#!/usr/bin/env bash
set -euo pipefail
root=$PWD
tag=$1
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export SHD_EPISODES=1 SHD_ROI_BITS=1 SHD_EPISODE_INPUT=1 SHD_SPIKE_IO=1 SHD_PORTS=1
export SHD_STATE_BITS=1 SHD_PREPACK_IO=1 SHD_IO_REGISTERS=128
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
mkdir -p delivery/obj
cp study/obj/{full_forward,full_backward,full_transport,native_plan,native_relay,full_inference}.o delivery/obj/
build=training/shd/build_full.sh
bash "$build" delivery/obj chaos >delivery/build.log 2>&1
for mode in MIX TAPE;do (
 echo "$mode"
 mkdir -p delivery/$mode/out
 cd delivery/$mode
 ln -sfn "$root/flow/ports/out/joint$tag.bin" out/
 export "FIT_$mode=1"
 FIT_PACKED=1 ../obj/chaos "$tag"
);done
echo unaligned
unset SHD_ALIGNED_START
bash "$build" delivery/obj inference >>delivery/build.log 2>&1
bash "$build" delivery/obj chaos >>delivery/build.log 2>&1
(cd flow/ports;POSITION_TEST=1 USE_IO_HEAD=1 "$root"/delivery/obj/chaos "$tag")
echo syncfirst
export SHD_ALIGNED_START=1 SHD_SYNC_FIRST=1
bash "$build" delivery/obj inference >>delivery/build.log 2>&1
bash "$build" delivery/obj chaos >>delivery/build.log 2>&1
(cd flow/ports;POSITION_TEST=1 USE_IO_HEAD=1 "$root"/delivery/obj/chaos "$tag")
echo finished
