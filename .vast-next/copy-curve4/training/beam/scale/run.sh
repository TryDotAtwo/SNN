#!/usr/bin/env bash
# From a staged disposable copy with schedule files already present.
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_89 SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
mkdir -p out/trans out/joint
if [[ ! -x cube-front/run ]];then
  SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 & front=$!
else front="";fi
if [[ ! -s out/joint/e24/weights.bin ]]; then
    if [[ ! -x cube-train/run ]]; then
        SHD_CUBE_FAST_BACKWARD=1 SHD_CUBE_EVENT_TRAIN=1 bash training/beam/build_cube_batch.sh train >train.log 2>&1
    fi
    (
        export CUBE_MMA_GRAD=1 CUBE_CREDIT=full CUBE_CORE_SAMPLES=32
        export CUBE_SEGMENTS=mixed CUBE_TURN=1 CUBE_EVENT_JOINT=1 CUBE_AUX_WEIGHT=0
        export CUBE_NEXT_WEIGHT=1 CUBE_EPOCHS=24 CUBE_EVENT_OUTPUT=out/joint/weights.bin
        cube-train/run pure-path-fit out/joint
    ) >out/joint/fit.log 2>&1
fi
if [[ -n "$front" ]]; then wait "$front";fi
if [[ ! -s out/trans/e24/final.bin ]]; then
    CUBE_PATH_ORDER=1 cube-front/run pure-big-fit out/trans >out/trans/fit.log 2>&1
fi
for epoch in 1 2 4 6 8 10 12 16 20 24;do
    diff <(grep "^fresh_epoch=$epoch " out/joint/fit.log) <(grep "^fresh_epoch=$epoch " out/trans/fit.log)
done
run() {
    local m=$1 d=$2 tag=$3
    if [[ -s $d/${tag}_summary.csv ]];then return; fi
    if [[ $m == trans ]];then
        CUBE_GRAPH=1 cube-front/run pure-frontier "$d" "$tag"
    else
        CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS="$d/weights.bin" cube-front/run pure-path-eval "$d" "$tag"
    fi
}
for epoch in 1 2 4 6 8 10 12 16 20 24;do
    for m in trans joint; do
        run "$m" "out/$m/e$epoch" "${m}_v$epoch"
    done
done
export CUBE_ROUTE_PANEL=test
run trans out/trans trans_test
run joint out/joint joint_test
CUBE_FRESH_CORE=1 run joint out/joint reset_test
CUBE_SILENCE_PREVIOUS=1 run joint out/joint silent_test
tar czf result.tgz out/host.txt out/panel* out/{joint,trans}/{fit.log,epochs.csv,*_summary.csv,*_test.csv,e*/*_summary.csv,e*/*_test.csv} out/trans/final.bin out/joint/{final.f32le,final.io,weights.bin}
date -u
