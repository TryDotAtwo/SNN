#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_WIDTH_BENCH=1 SHD_STREAM_WARPS=$1 SHD_IO_REGISTERS=$2
export SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SHD_ROUTE_SCALE=64 SHD_SPIKE_IO=1
export SHD_EPISODES=1 SHD_ALIGNED_START=1 SHD_PREPACK_IO=1 SHD_STATE_BITS=1 USE_IO_HEAD=1
export SHD_EPISODE_INPUT=1
export NVCC_PREPEND_FLAGS="-DSHD_STREAM_FINE -DSHD_HIDDEN_RING -DSHD_MEMORY -DSHD_CELL_IO -DSHD_SPIKE_IO -DSHD_EPISODES -DSHD_PREPACK_IO -DSHD_WIDTH_BENCH"
if [[ $3 == sample ]];then
 export SHD_ROI_BITS=1 NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_ROI_BITS"
else
 unset SHD_ROI_BITS
fi
d=width$1
log=width/w$1r$2$3${SHD_STREAM_PLACEMENT:-}${SHD_SUFFIX:-}
if [[ -n ${SHD_SUM_WARPS:-} ]];then
 export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_SERVICE_BUILD"
 if [[ -n ${SHD_SERVICE_STATS:-} ]];then export NVCC_PREPEND_FLAGS="$NVCC_PREPEND_FLAGS -DSHD_SERVICE_STATS";fi
fi
mkdir -p width
if [[ ! -s $d/full_forward.o || ! -s $d/native_plan.o ]];then
 bash training/shd/build_full.sh "$d" beam-prepare >"$log.build" 2>&1
else
 bash training/shd/build_full.sh "$d" inference >"$log.build" 2>&1
fi
bash training/shd/build_full.sh "$d" chaos >>"$log.build" 2>&1
"$d/chaos" "${4:-216}" >"$log.txt"
grep -A3 'Compiling entry function.*kernel.*ELb1EEE' "$log.build"|head -4|tail -2 >>"$log.txt"
tail -5 "$log.txt"
