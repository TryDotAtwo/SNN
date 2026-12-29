#!/bin/bash
set -eu
source <(head -4 training/shd/mast_stream.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PAIR"
d=mast/pair
mkdir -p "$d"/{obj,short,long}
cp mast/streamobj/*.o "$d/obj/"
bash training/shd/build_full.sh "$d/obj" chaos >"$d/build" 2>&1
export ONLY_SNN=1
for mode in short long;do
 (cd "$d/$mode";ln -sfn ../../series series
 if [[ $mode == long ]];then export THROUGH=1;fi
 ../obj/chaos >run.log 2>&1)
done
echo finished
