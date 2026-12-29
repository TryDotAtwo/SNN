#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-lattice
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

work=$PWD
packed=$work/build-packed
compact=$work/build-compact
mkdir -p "$compact"
cd source
base=( -O3 -std=c++17 -arch=sm_86 -Xcompiler=-fPIC --maxrregcount=128
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12
       -DHYBRID_REGION_CAPACITY_GROUPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
       -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 -DHYBRID_REGION_SHARED_EDGE_WORDS=12
       -DHYBRID_REGION_SHARED_TENSOR_BIAS=0 -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1
       -DHYBRID_REGION_RELAY_FINISH_PERIOD=4 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1
       -DHYBRID_REGION_SCHEDULER_LAYOUT=1 -DHYBRID_REGION_LDMATRIX_WEIGHTS=0
       -DHYBRID_REGION_PACK_CURRENT=2 -DHYBRID_REGION_TICK_UNROLL=1
       -DHYBRID_REGION_MMA_BEFORE_RECEIVE=0 -DHYBRID_REGION_CUDA_WEIGHT_VECTOR=1
       -DHYBRID_REGION_RELAY_IDLE_NS=64 -DHYBRID_REGION_RELAY_IDLE_PERIOD=1
       -DHYBRID_REGION_LATTICE_RETURN_PAIRS=4 -DHYBRID_REGION_TILE_ROTATION=0
       -DHYBRID_REGION_CUDA_EPILOGUE=0 )
nvcc "${base[@]}" -I.vast-next/inside_fold_schedule -I. -I"$packed" -Xptxas=-v \
    -c training/shd/full_inference.cu -o "$compact/full_inference.o" >"$work/results/build-compact.log" 2>&1
for object in full_forward native_plan native_relay; do
    ln -sf "$packed/$object.o" "$compact/$object.o"
done
bash training/shd/build_full.sh "$compact" >"$work/results/link-compact.log" 2>&1
touch "$work/compact-build.ready"
