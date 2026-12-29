#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_PROBE"
d=mast/probe
mkdir -p "$d/obj"
cp mast/streamobj/*.o "$d/obj/"
bash training/shd/build_full.sh "$d/obj" chaos >"$d/build" 2>&1
cd mast/pair/long
ONLY_SNN=1 THROUGH=1 ../../probe/obj/chaos
echo finished
