#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_WHOLE -DSHD_RESTART -DSHD_DELIVERY -DSHD_ABLATE -DSHD_EI"
export ONLY_SNN=1 THROUGH=1 CUT=0
unset CLEAR_STATE REPLAY_STREAM MAST_TOPOLOGY EI_SYNC
d=mast/ei_warp
mkdir -p "$d/obj"
cp mast/global/whole/obj/{full_inference,native_plan,native_relay}.o "$d/obj/"
bash training/shd/build_full.sh "$d/obj" mast-forward >"$d/forward" 2>&1
SHD_REBUILD_BACKWARD=1 bash training/shd/build_full.sh "$d/obj" chaos >"$d/build" 2>&1
cd "$d"
for pct in 0 10 20 35 50;do
 echo "starting $pct"
 mkdir -p "$pct"
 (cd "$pct";ln -sfn ../../series series
 export EI_PERCENT=$pct
 if [[ $pct == 0 ]];then
  cp ../../global/whole/SNN.stream.bin .
  REPLAY_STREAM=1 ../obj/chaos >train.log 2>&1
 else
  ../obj/chaos >train.log 2>&1
 fi
 mv raw.bin baseline.bin
 grep -E '^EI |training_seconds|active 6933|part2' train.log
 for c in 0 24;do
  CUT=$c REPLAY_STREAM=1 EI_SYNC=1 ../obj/chaos >sync$c.log 2>&1
  tail -1 sync$c.log
 done)
done
tar czf results.tgz {0,10,20,35,50}/{train.log,sync0.log,sync24.log,baseline.bin}
echo finished
