#!/bin/bash
set -eu
source <(head -4 training/shd/mast_pair.sh)
export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_DELIVERY"
export ONLY_SNN=1 THROUGH=1
d=mast/delivery
mkdir -p "$d"/{obj,sync,async}
cp mast/streamobj/*.o "$d/obj/"
SHD_LOCKSTEP=1 NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LOCKSTEP" bash training/shd/build_full.sh "$d/obj" mast-forward >"$d/build" 2>&1
bash training/shd/build_full.sh "$d/obj" chaos >>"$d/build" 2>&1
cp "$d/obj/chaos" "$d/sync/"
cp mast/streamobj/full_forward.o "$d/obj/"
nvcc -arch=sm_86 "$d/obj"/{chaos,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o "$d/async/chaos"
for mode in sync async;do
 (cd "$d/$mode";ln -sfn ../../series series
 cp ../../pair/long/SNN.stream.bin .
 timeout 600 ./chaos >train.log 2>&1
 mv raw.bin original.bin
 REPLAY_STREAM=1 timeout 100 ./chaos >repeat.log 2>&1
 if cmp -s original.bin raw.bin;then echo "$mode identical";else echo "$mode differs";fi)
done
echo finished
