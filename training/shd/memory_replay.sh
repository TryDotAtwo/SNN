#!/usr/bin/env bash
# In an isolated checkout with the native graph files. Use a separate directory per horizon.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY"
extra=()
if [[ $1 == trace || $1 == free ]];then
 export MEMORY_PROBE=1
 export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_TRACE"
 if [[ $1 == free ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_BLIND";fi
 shift
 for code in "$@";do [[ $code != 302 && $code != 306 ]] || exit 2;done
fi
if [[ $1 == long ]];then
 export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_LONG"
 extra=(-DSHD_LONG)
 shift
 for code in "$@";do [[ $code == 104 || $code == 116 ]] || exit 2;done
fi
mkdir -p out
nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv >out/device.txt
bash training/shd/build_full.sh memobj beam-prepare
bash training/shd/build_full.sh memobj chaos
g++ -std=c++17 -O2 "${extra[@]}" training/shd/memory_prior.cpp -o memobj/prior
memobj/prior >prior.csv
memobj/chaos "$@"

