#!/usr/bin/env bash
set -euo pipefail
root=$PWD
tag=$1
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export SHD_EPISODES=1 SHD_ROI_BITS=1 SHD_EPISODE_INPUT=1 SHD_SPIKE_IO=1 SHD_PORTS=1 SHD_ALIGNED_START=1
export SHD_STATE_BITS=1 SHD_PREPACK_IO=1 SHD_IO_REGISTERS=128
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
for name in quarter half;do (
 echo "$name"
 export SHD_PRUNE_TILES=4
 if [[ $name == half ]];then export SHD_PRUNE_TILES=2;fi
 d=study/$name/obj
 mkdir -p "$d"
 cp study/obj/{full_forward,full_backward,full_transport,native_plan,native_relay}.o "$d/"
 bash training/shd/build_full.sh "$d" inference >"$d/build.log" 2>&1
 bash training/shd/build_full.sh "$d" chaos >>"$d/build.log" 2>&1
 cd study/$name
 USE_IO_HEAD=1 obj/chaos "$tag"
 mkdir -p adapted/out
 ln -sfn "$PWD/out/joint$tag.bin" adapted/out/
 cd adapted
 FIT_PACKED=1 ../obj/chaos "$tag"
);done
echo finished
