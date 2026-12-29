#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv >host.txt
if [[ ! -f ready ]];then
 bash training/shd/build_full.sh obj beam-prepare >build.log 2>&1
 touch ready
fi
name=streams
flags=()
if [[ ${1:-} == ring ]];then flags=(-DRING); name=ring;fi
if [[ ${1:-} == fine ]];then
    flags=(-DRING -DSHD_STREAM_FINE); name=fine
    mkdir -p fineobj
    NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE bash training/shd/build_full.sh fineobj inference >finebuild.log 2>&1
fi
base=obj
if [[ $name == fine ]];then base=fineobj;fi
nvcc -O3 -std=c++17 -arch=sm_86 "${flags[@]}" -Itraining/shd -I.vast-next/inside_fold_schedule training/shd/streams.cu "$base"/full_inference.o obj/{full_forward,native_plan,native_relay}.o -o "$name"
./"$name" >"$name.csv"
wc -l "$name.csv"
