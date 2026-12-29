#!/usr/bin/env bash
# From the project root. Use an unused results directory containing out/{core,joint}.
set -euo pipefail
net="$PWD/cube-front/run"
cd "${1:?path to staged weights}"
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0 CUBE_GRAPH=0
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_ROUTE_PANEL=large
export CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
unset CUBE_TURN CUBE_TURN_TRACE CUBE_TURN_MAP CUBE_EVENT_FIT CUBE_EVENT_JOINT CUBE_NEXT_WEIGHT
unset CUBE_REPLAY_TRACE CUBE_EVENT_ONCE CUBE_ONSET CUBE_BLIND_TURN CUBE_CLEAR_TRACE
unset CUBE_RESPONSE_MODE CUBE_RESPONSE_TABLE CUBE_TURN_SCRIPT CUBE_CALIBRATION_OUTPUT
unset CUBE_SPIKE_PACK CUBE_SPIKE_WEIGHTS CUBE_SILENCE_PREVIOUS
run() (
  local model=$1 mode=$2 tag=$3
  export CUBE_EVENT_RESET=0 CUBE_TURN=1
  if [[ "$mode" == perm ]]; then export CUBE_SPIKE_PACK=1; fi
  export CUBE_SPIKE_WEIGHTS=out/$model/$mode.bin
  "$net" pure-path-eval "out/$model" "$tag"
)
mkdir -p out/trans
if [[ ! -s out/trans/final.bin ]]; then
  CUBE_PATH_ORDER=1 "$net" pure-big-fit out/trans >out/transformer.log 2>&1
fi
CUBE_GRAPH=1 "$net" pure-frontier out/trans transformer
run core  perm core
run joint perm joint
run core  weights core_dense
run joint weights joint_dense
