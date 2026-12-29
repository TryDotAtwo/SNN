#!/usr/bin/env bash
# Apply lif.patch in a separate copy before building these variants.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_WIDTH_BENCH=1 SHD_STREAM_WARPS=12 SHD_IO_REGISTERS=128
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64 SHD_SPIKE_IO=1
export SHD_EPISODES=1 SHD_ALIGNED_START=1 SHD_PREPACK_IO=1 SHD_STATE_BITS=1 USE_IO_HEAD=1
export SHD_EPISODE_INPUT=1 SHD_ROI_BITS=1
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_WIDTH_BENCH -DSHD_ROI_BITS"
d=width12
mkdir -p lif
if [[ ${1:-} == compare ]];then
  # Use the same calibrated decoder as in the initial sweep.
  for v in base lop delta base delta lop base;do
    lif/"$v" 216 >"lif/$v.cal"
    grep 'batch 216 64 8' "lif/$v.cal" | sed "s/^/$v /"
  done >lif/calibrated.log
  cat lif/calibrated.log
  exit 0
fi
bash training/shd/build_full.sh "$d" chaos-objects >lif/link 2>&1
for v in "$@";do
 (
  case $v in
    base) ;;
    delta) export SHD_LIF_DELTA=1;;
    dual) export SHD_INFERENCE_JOINT_PARAMETERS=1 NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LIF_DUAL";;
    pair) export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LIF_PAIR";;
    lop) export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LIF_LOP";;
    both) export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LIF_PAIR -DSHD_LIF_LOP";;
    *) exit 2;;
  esac
  echo "$v"
  bash training/shd/build_full.sh "$d" inference >lif/$v.build 2>&1
  nvcc -arch=sm_86 "$d"/{chaos,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o lif/$v
  cuobjdump -sass "$d"/full_inference.o |awk '/Function :/{f=($0~/kernel.*ELb1EEE/)} f && /\/\*[0-9a-f]+\*\// && /;/ {sub(/;.*/,"");print}' >lif/$v.sass
  grep -A3 'Compiling entry function.*kernel.*ELb1EEE' lif/$v.build|head -4|tail -2 >lif/$v.txt
  lif/$v 216 >>lif/$v.txt
  grep -E 'stage |batch 216 64 8|spill|registers' lif/$v.txt
 )
done
