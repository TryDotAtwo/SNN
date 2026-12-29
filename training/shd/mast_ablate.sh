#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_DELIVERY -DSHD_ABLATE"
d=mast/ablate
mkdir -p "$d/obj"
cp mast/streamobj/*.o "$d/obj/"
bash training/shd/build_full.sh "$d/obj" chaos >"$d/build" 2>&1
cd "$d"
ln -sfn ../series series
ln -sfn ../delivery/async/SNN.stream.bin SNN.stream.bin
cp ../delivery/async/original.bin baseline.bin
cp ../delivery/async/raw.bin repeat.bin
export ONLY_SNN=1 REPLAY_STREAM=1 THROUGH=1
unset CLEAR_STATE
for mode in 1 2 4 7 8 16 24 31 32 64 95 127 reset;do
 if [[ $mode == reset ]];then export CLEAR_STATE=1 CUT=0;else export CUT=$mode;fi
 obj/chaos >"$mode.log" 2>&1
 mv raw.bin "$mode.bin"
 echo "$mode"
 grep -E '^cut |^active |^SNN part2' "$mode.log"
done
tar czf results.tgz baseline.bin repeat.bin {1,2,4,7,8,16,24,31,32,64,95,127,reset}.{bin,log}
echo finished
