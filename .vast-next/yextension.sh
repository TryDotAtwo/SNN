#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0

trap 'echo $? > adjust.exit' EXIT
[[ -f out/hard18.csv && -s metrics/trans_test_e80_w9216_summary.csv ]]
while ! test -s eval.exit; do sleep 10;done
[[ $(cat eval.exit) == 0 ]]
widths=(5184 9216)
# A second correction is only useful after a material timing miss.
for i in 3; do
  w=$(./width "${widths[@]}")
  if [[ $w == 0 ]];then break;fi
  tag=trans_test_e80_w$w
  echo "budget beam $w"
  if ! test -s metrics/${tag}_summary.csv; then
     CUBE_WIDTH=$w CUBE_GRAPH=1 wide/cube-front/long pure-frontier out/trans/e80 "$tag"
     cp out/trans/e80/${tag}_{test,summary}.csv metrics/
     tar czf match.tmp metrics out/{host.txt,hard*.csv,validation*.csv,trans/fit.log,trans/epochs.csv}
     mv match.tmp snap.tgz
  fi
  widths+=("$w")
done
date -u
