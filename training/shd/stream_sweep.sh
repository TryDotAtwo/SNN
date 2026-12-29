#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export SHD_SPIKE_IO=1 SHD_ARCH_STREAM=1 SHD_CARRY_STREAM=1 SHD_EPISODES=1 SHD_PREPACK_IO=1 SHD_STATE_BITS=1
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_ARCH_STREAM"
mkdir -p stream
if [[ ! -s streamobj/full_forward.o ]];then bash training/shd/build_full.sh streamobj beam-prepare >stream/prepare 2>&1;fi
bash training/shd/build_full.sh streamobj chaos-objects >stream/link 2>&1
ck=$1;shift
for name in "$@";do
 (
  export SHD_ROI_BITS=1 SHD_INPUT_STRIPES=1
  case "$name" in
  direct) unset SHD_INPUT_STRIPES;;
  stripe) ;;
  raw) unset SHD_STATE_BITS;;
  early) export SHD_STREAM_EARLY=3;;
  vector) export SHD_INFERENCE_CUDA_WEIGHT_VECTOR=2;;
  all) unset SHD_ROI_BITS;;
  allearly) unset SHD_ROI_BITS;export SHD_STREAM_EARLY=3;;
  alldirect) unset SHD_ROI_BITS SHD_INPUT_STRIPES;;
  allraw) unset SHD_ROI_BITS SHD_STATE_BITS;;
  allvector) unset SHD_ROI_BITS;export SHD_INFERENCE_CUDA_WEIGHT_VECTOR=2;;
  threshold) export SHD_INFERENCE_PARAMETER_ABLATION=1;;
  leak) export SHD_INFERENCE_PARAMETER_ABLATION=2;;
  adapt) export SHD_INFERENCE_ADAPTATION_ABLATION=1;;
  reset) export SHD_INFERENCE_HARD_RESET_ABLATION=1;;
  joint) export SHD_INFERENCE_JOINT_PARAMETERS=1;;
  shuffle) export SHD_INFERENCE_JOINT_PARAMETERS=2;;
  *) exit 2;;
  esac
  bash training/shd/build_full.sh streamobj inference >stream/$name.build 2>&1
  nvcc -arch=sm_86 streamobj/{chaos,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o streamobj/chaos
  streamobj/chaos "$ck" >stream/$name.txt
  grep -A3 'Compiling entry function.*kernel.*ELb1EEE' stream/$name.build|head -4|tail -2 >>stream/$name.txt
  echo "$name";tail -3 stream/$name.txt
 )
done
