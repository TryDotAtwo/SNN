#!/usr/bin/env bash
set -euo pipefail
arm=$1
side=$2
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
[[ -f .cube-experiment-copy ]]
trap 'echo $? > run.exit' EXIT
mkdir -p "out/$arm" out/val
if ! test -e staged; then
   (nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv;nvcc --version;rustc --version) >out/$arm-host.txt
   touch .cube-experiment-copy
   rustc --edition=2021 training/beam/scale/stage.rs -o stage
   ./stage "$side"
   rustc --edition=2021 training/beam/scale/fixed.rs -o prepare
   ./prepare
   touch staged
fi
if [[ $arm == trans ]];then
   if ! test -x cube-front/run; then
      SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1
   fi
   if [[ ! -e out/trans/e48/final.bin ]];then
      CUBE_PATH_ORDER=1 cube-front/run pure-big-fit out/trans >out/trans/fit.log 2>&1
   fi
   tar czf trans.tgz out/trans-host.txt out/trans/{fit.log,epochs.csv,final.bin}
else
   if ! test -x cube-front/run; then
      SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 & front=$!
   else front="";fi
   if ! test -x cube-train/run;then
      SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >train.log 2>&1
   fi
   if [[ ! -s out/joint/e48/weights.bin ]];then
      (
        export CUBE_MMA_GRAD=1 CUBE_CREDIT=full CUBE_CORE_SAMPLES=32 CUBE_SEGMENTS=mixed CUBE_TURN=1 
        export CUBE_EVENT_JOINT=1 CUBE_AUX_WEIGHT=0 CUBE_NEXT_WEIGHT=1 CUBE_EPOCHS=48 CUBE_EVENT_OUTPUT=out/joint/weights.bin
        cube-train/run pure-path-fit out/joint
      ) >out/joint/fit.log 2>&1
   fi
   if [[ -n $front ]];then wait "$front";fi
fi
for e in 1 4 8 12 16 24 32 40 48;do
    d=out/$arm/e$e
    tag=${arm}_v${e}_w8
    if [[ ! -e out/val/${tag}_summary.csv ]];then
        if [[ $arm == trans ]];then
            CUBE_GRAPH=1 cube-front/run pure-frontier "$d" "$tag"
        else
            CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS="$d/weights.bin" cube-front/run pure-path-eval "$d" "$tag"
        fi
        cp "$d"/${tag}_*.csv out/val/
    fi
done
if [[ $arm == trans ]];then tar czf val.tgz out/val;exit 0;fi
if [[ ! -f out/trans/final.bin || ! -f out/val/trans_v48_w8_summary.csv ]];then echo "Staged SNN. Extract trans.tgz and val.tgz here and resume this script for paired timings."; exit 0; fi
diff <(grep "^fresh_epoch=" out/joint/fit.log) <(grep "^fresh_epoch=" out/trans/fit.log)
export CUBE_ROUTE_PANEL=test
CUBE_GRAPH=1 cube-front/run pure-frontier out/trans trans_w8
CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS=out/joint/weights.bin cube-front/run pure-path-eval out/joint joint_w8
CUBE_FRESH_CORE=1 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS=out/joint/weights.bin cube-front/run pure-path-eval out/joint reset_w8
mkdir -p out/sweep
cp out/val/*csv out/{joint,trans}/*_w8_*.csv out/sweep/
tar czf result.tgz out/*-host.txt out/panel* out/{joint,trans}/{fit.log,epochs.csv} out/sweep out/trans/final.bin out/joint/{final.f32le,final.io,weights.bin}
date -u
