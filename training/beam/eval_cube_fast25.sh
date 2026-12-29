#!/usr/bin/env bash
# From project root, with target/out/joint/{final.io,final.f32le,perm.bin,weights.bin}.
set -euo pipefail
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 SHD_CUBE_COUNTS=1 SHD_CUBE_PACKED_CARRY=1
export SHD_INFERENCE_SCHEDULE=compact SHD_ROUTE_SCALE=64 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
export CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_ROUTE_PANEL=large
export CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
unset CUBE_TURN_TRACE CUBE_TURN_MAP CUBE_EVENT_FIT CUBE_EVENT_JOINT CUBE_BLIND_TURN CUBE_TURN_SCRIPT
unset CUBE_SILENCE_PREVIOUS CUBE_RESPONSE_TABLE CUBE_RESPONSE_MODE CUBE_ONSET CUBE_EVENT_ONCE
unset SHD_CUBE_HALF_SLAB SHD_CUBE_LOCK25 SHD_INFERENCE_LINK_BASE
data=$(cd "${1:?data directory}" && pwd -P)
base=$PWD/cube-front
mkdir -p "$data/logs" "$data/out/joint" cube-variants/half
logs=$data/logs
if [[ ${2:-all} == all ]]; then
date -u
bash training/beam/build_cube_batch.sh front >"$logs/base.log" 2>&1 & bp=$!
bash training/shd/build_full.sh cube-variants/half support >"$logs/support.log" 2>&1 & sp=$!
for lib in beam_readout_fit beam_topk_fit;do
 nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler=-fPIC -c training/shd/$lib.cu -o cube-variants/$lib.o
done
wait "$bp"
wait "$sp"
date -u
fi
run() (
  export LD_LIBRARY_PATH="$1:${LD_LIBRARY_PATH:-}"
  cd "$data"
  export CUBE_SPIKE_PACK=$3
  if [[ $3 == 1 ]]; then export CUBE_SPIKE_WEIGHTS=out/joint/perm.bin
  else export CUBE_SPIKE_WEIGHTS=out/joint/weights.bin; fi
  "$base/run" pure-path-eval out/joint "$2"
)
variant() (
  name=$1
  export SHD_CUBE_HALF_SLAB=$2 SHD_CUBE_LOCK25=$3 CUBE_UNROLL=$4 CUBE_EARLY=$5
  dir=$PWD/cube-variants/$name
  mkdir -p "$dir"
  cp "$base/region_training_device.cuh" "$dir/"
  bash training/shd/build_full.sh "$dir" cube-forward >"$logs/$name.log" 2>&1
  nvcc -shared -arch=sm_89 -Xcompiler=-fPIC "$PWD/cube-variants/host$2/shd_full_cuda.o" \
    cube-variants/half/{full_backward,full_transport}.o "$dir/full_forward.o" \
    "$base"/{full_inference,native_plan,native_relay}.o cube-variants/beam_{readout,topk}_fit.o \
    -lcublas -lcusolver -o "$dir/libshd_cuda.so"
)
if [[ ${2:-all} == cells ]]; then
  variant early_cells 1 2 1 1 & one=$!
  variant two_cells 1 2 2 1 & two=$!
  wait "$one";wait "$two"
  export CUBE_EVENT_RESET=1
  run "$PWD/cube-variants/early_cells" early_cells 1
  run "$PWD/cube-variants/two_cells" two_cells 1
  run "$PWD/cube-variants/early_cells" dense_cells 0
  cd "$data"
  unset CUBE_TURN CUBE_EVENT_RESET
  CUBE_GRAPH=1 "$base/run" pure-frontier out/trans transformer
  exit
fi
if [[ ${2:-all} == combine ]]; then
  variant plain_early 0 1 1 1 & one=$!
  variant plain_two 0 1 2 1 & two=$!
  variant half_two 1 1 2 1 & three=$!
  wait "$one"; wait "$two"; wait "$three"
  for name in plain_early plain_two half_two;do run "$PWD/cube-variants/$name" "$name" 1;done
  exit
fi
if [[ ${2:-all} == carry ]]; then
  run "$base" base_dense 0
  run "$PWD/cube-variants/fp16" fp16_dense 0
  export CUBE_EVENT_RESET=1
  run "$base" base_reset 1
  run "$PWD/cube-variants/fp16" fp16_reset 1
  exit
fi
mkdir -p cube-variants/host{0,1}
cp cube-variants/half/shd_full_cuda.o cube-variants/host0/
SHD_CUBE_HALF_SLAB=1 bash training/shd/build_full.sh cube-variants/host1 support-model >"$logs/pack.log" 2>&1
variant fixed 0 1 1 0 & one=$!
variant fp16 1 0 1 0 & two=$!
variant fast 1 1 1 0 & three=$!
wait "$one"; wait "$two"; wait "$three"
variant early 1 1 1 1 & one=$!
variant unroll2 1 1 2 0 & two=$!
variant unroll5 1 1 5 0 & three=$!
wait "$one"; wait "$two"; wait "$three"
date -u
for i in {1..180};do test -s "$data/out/joint/final.io" && break; sleep 2;done
run "$base" base 1
for name in fixed fp16 fast early unroll2 unroll5;do run "$PWD/cube-variants/$name" "$name" 1;done
date -u
