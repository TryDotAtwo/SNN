#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export ONLY_SNN=1 THROUGH=1
unset CLEAR_STATE REPLAY_STREAM MAST_TOPOLOGY
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_WHOLE -DSHD_RESTART -DSHD_DELIVERY -DSHD_ABLATE -DSHD_MAST_TOPOLOGY"
d=mast/topologies
mkdir -p "$d"/{weak,warp,block,full}
cp mast/global/whole/{train.log,baseline.bin} "$d/full/"
mkdir -p "$d/weak/obj"
cp mast/global/whole/obj/{full_inference,native_plan,native_relay}.o "$d/weak/obj/"
bash training/shd/build_full.sh "$d/weak/obj" mast-forward >"$d/weak/forward" 2>&1
SHD_REBUILD_BACKWARD=1 bash training/shd/build_full.sh "$d/weak/obj" chaos >"$d/weak/build" 2>&1
build_local(){
 local k=$1
 export MAST_TOPOLOGY=$k
 if [[ -z ${REUSE_LOCAL:-} || ! -s $d/$k/obj/full_forward.o ]];then
  bash training/shd/build_full.sh "$d/$k/obj" mast-forward >"$d/$k/build" 2>&1
 fi
 nvcc -arch=sm_86 "$d/weak/obj"/{chaos,full_backward,full_transport,full_inference,native_plan,native_relay}.o "$d/$k/obj/full_forward.o" -lcublas -o "$d/$k/obj/chaos"
}
(build_local warp && build_local block) &
job=$!
for k in weak warp block;do
 if [[ $k == warp ]];then wait "$job";fi
 echo "starting $k"
 (cd "$d/$k";ln -sfn ../../series series
  MAST_TOPOLOGY=$k obj/chaos >train.log 2>&1
  mv raw.bin baseline.bin
  tail -9 train.log)
done
cd "$d"
tar czf results.tgz {weak,warp,block,full}/{train.log,baseline.bin}
echo finished
