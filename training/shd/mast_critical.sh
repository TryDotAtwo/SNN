#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_CRITICAL"
d=mast/critical
mkdir -p "$d/obj"
export ONLY_SNN=1 THROUGH=1
if [[ ${1:-} == train ]];then
 for mode in 0 "$2";do
  (mkdir -p "$d/c$mode";cd "$d/c$mode";ln -sfn ../../series series
   cp ../../pair/long/SNN.stream.bin .
   SETTING=$mode ../obj/chaos >train.log 2>&1
   FINAL_ONLY=1 MEASURE=1 ../obj/chaos >imp.log)
 done
else
 cp mast/streamobj/*.o "$d/obj/"
 bash training/shd/build_full.sh "$d/obj" mast-forward >"$d/build" 2>&1
 bash training/shd/build_full.sh "$d/obj" chaos >>"$d/build" 2>&1
 cd mast/pair/long
 MEASURE=1 ../../critical/obj/chaos >../../critical/imp.log
fi
echo finished
