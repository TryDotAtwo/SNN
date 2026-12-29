#!/usr/bin/env bash
set -euo pipefail
root=$PWD
tag=$1
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS"
for arm in ports quarter half;do (
 echo "$arm"
 ref=study/$arm
 if [[ $arm == ports ]];then ref=flow/ports;fi
 d=solo/$arm
 mkdir -p "$d"/{obj,out}
 cp "$ref"/obj/{full_forward,full_backward,full_transport,native_plan,native_relay,full_inference}.o "$d/obj/"
 ln -sfn "$root/$ref/out/joint$tag.bin" "$d/out/"
 bash training/shd/build_full.sh "$d/obj" chaos >"$d/build.log" 2>&1
 cd "$d"
 FIT_PACKED=1 FIT_SINGLE=1 obj/chaos "$tag"
);done
echo finished
