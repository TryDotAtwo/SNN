#!/bin/bash
set -eu
source <(head -4 training/shd/mast.sh)
export SHD_PERSIST=1 SHD_EPISODES=1 SHD_ROI_BITS=1 SHD_EPISODE_INPUT=1 SHD_SPIKE_IO=1 SHD_PORTS=1 SHD_STATE_BITS=1 SHD_PREPACK_IO=1 SHD_IO_REGISTERS=128
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PERSIST -Xcompiler=-march=native"
d=mast/persistent
mkdir -p "$d"/{out,obj}
ln -sfn ../../SNN.stream.bin "$d/out/joint312.bin"
ln -sfn ../series "$d/series"
cp mast/obj/{full_backward,full_transport,native_plan,native_relay,full_forward}.o "$d/obj/"
if [[ ${1:-} != host ]];then bash training/shd/build_full.sh "$d/obj" inference >"$d/build" 2>&1;fi
if [[ ${1:-} == device ]];then exit;fi
bash training/shd/build_full.sh "$d/obj" chaos >"$d/hostbuild" 2>&1
cd "$d"
stdbuf -oL obj/chaos 312
