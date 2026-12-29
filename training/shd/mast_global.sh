#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
base="$NVCC_PREPEND_FLAGS -DSHD_DELIVERY -DSHD_ABLATE -DSHD_RESTART"
export ONLY_SNN=1 THROUGH=1
unset CLEAR_STATE REPLAY_STREAM
for arm in whole legacy;do
 d=mast/global/$arm
 mkdir -p "$d/obj"
 cp mast/streamobj/*.o "$d/obj/"
 export NVCC_PREPEND_FLAGS="$base"
 if [[ $arm == whole ]];then
  export NVCC_PREPEND_FLAGS="$base -DSHD_WHOLE"
  bash training/shd/build_full.sh "$d/obj" mast-forward >"$d/forward" 2>&1
 fi
 bash training/shd/build_full.sh "$d/obj" chaos >"$d/build" 2>&1
 (cd "$d";ln -sfn ../../series series
  obj/chaos >train.log 2>&1
  mv raw.bin baseline.bin
  echo "$arm trained";tail -8 train.log)
done
cd mast/global
for arm in whole legacy;do
 (cd "$arm"
 export REPLAY_STREAM=1
 for mode in 0 1 2 4 7 8 16 24 31 32 64 95 127 reset;do
  if [[ $mode == reset ]];then export CLEAR_STATE=1 CUT=0;else export CUT=$mode;fi
  obj/chaos >"$mode.log" 2>&1
  mv raw.bin "$mode.bin"
  echo "$arm $mode";tail -3 "$mode.log"
 done)
done
tar czf outputs.tgz {whole,legacy}/*.log {whole,legacy}/{baseline,0,1,2,4,7,8,16,24,31,32,64,95,127,reset}.bin
echo finished
