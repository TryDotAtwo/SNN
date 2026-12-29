#!/usr/bin/env bash
set -euo pipefail
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_FLOW -DSHD_PORTS -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ROI_BITS -DSHD_WINDOW_HEAD -DSHD_RECALL -DSHD_MAST -DSHD_MAST_STREAM"
d=mast/streamobj
mkdir -p "$d"
cp mast/obj/{full_backward,full_transport,native_plan,native_relay,full_inference}.o "$d/"
if [[ -z ${REUSE_FORWARD:-} ]];then bash training/shd/build_full.sh "$d" mast-forward >mast/streambuild.log 2>&1;fi
bash training/shd/build_full.sh "$d" chaos >>mast/streambuild.log 2>&1
cd mast
if [[ -n ${REPLAY_STREAM:-} ]];then
 echo reset
 RESET_EACH=1 streamobj/chaos
 echo untraced
 NO_TRACE=1 streamobj/chaos
 echo traced
fi
streamobj/chaos
echo finished
