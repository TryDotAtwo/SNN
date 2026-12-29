#!/bin/bash
set -eu
cd mast/topologies/warp
export ONLY_SNN=1 THROUGH=1 REPLAY_STREAM=1 CUT=0 MAST_TOPOLOGY=warp
for k in block original;do
 if [[ $k == block ]];then
  exe=../block/obj/chaos
 else
  exe=../../global/whole/obj/chaos
  export CUT=24
 fi
 "$exe" >"$k.log" 2>&1
 mv raw.bin "$k.bin"
 tail -4 "$k.log"
 if cmp -s "$k.bin" baseline.bin;then echo "$k identical";else echo "$k differs";fi
done
cd ..
tar czf all.tgz {weak,warp,block,full}/{train.log,baseline.bin} warp/{block,original}.{log,bin}
