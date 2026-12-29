#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0

# Run on the 3070 assigned to the transformer. Only one process owns this GPU.
root=$PWD
trap 'echo $? > eval.exit' EXIT
while [[ ! -s deep.exit ]];do sleep 4; done
[[ $(cat deep.exit) == 0 ]]
mkdir -p val/out metrics
cp out/panel* val/out/
for m in 18 36;do
  if [[ -f out/validation$m.csv ]];then
     cp out/validation$m.csv val/out/hard$m.csv
  fi
done
cp base/trans/trans_e24_w1280_{summary,test}.csv metrics/
run(){
  local model=$1 epoch=$2 panel=$3 width=$4
  local tag=${model}_${panel}_e${epoch}_w${width} dir=$root/out/$model/e$epoch
  if [[ "$epoch" == 24 ]];then dir=$root/base/$model;fi
  if [[ -s metrics/${tag}_summary.csv ]];then return;fi
  echo "$(date -u +%T) start $tag"
  (
    if [[ "$panel" == val ]];then cd val;fi
    export CUBE_WIDTH=$width
    if [[ $model == trans ]];then
      CUBE_GRAPH=1 "$root/wide/cube-front/long" pure-frontier "$dir" "$tag"
    else
      CUBE_GRAPH=0 CUBE_TURN=1 CUBE_EVENT_RESET=0 CUBE_SPIKE_WEIGHTS="$dir/weights.bin" "$root/wide/cube-front/long" pure-path-eval "$dir" "$tag"
    fi
  )
  cp "$dir"/${tag}_{test,summary}.csv metrics/
  tar czf snap.tmp metrics out/{host.txt,hard*.csv,validation*.csv,trans/fit.log,trans/epochs.csv}
  mv snap.tmp snap.tgz
}
run joint 24 val 64
for e in 24 32 40 48 56 64 72 80;do
   run trans "$e" val 320
done
run trans 48 test 1280
run trans 80 test 256
run trans 80 test 1280
for e in 32 40 48 56 64 72 80;do
  echo "waiting for e$e"
  while [[ ! -s out/joint/e$e/weights.bin ]];do sleep 7;done
  run joint "$e" val 64
  if [[ $e == 48 || $e == 80 ]];then run joint "$e" test 256;fi
done
date -u
