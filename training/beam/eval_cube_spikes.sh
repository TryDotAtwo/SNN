#!/usr/bin/env bash
# Run from repo root with staged weights. The Rust search alone keeps full boards.
set -euo pipefail
net=$PWD/cube-front/run
cd "${1:?path to staged weights}"
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_ROUTE_PANEL=large
export CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
unset CUBE_ONSET CUBE_EVENT_ONCE CUBE_TURN CUBE_TURN_TRACE CUBE_CLEAR_TRACE CUBE_BLIND_TURN
unset CUBE_TURN_MAP CUBE_RESPONSE_MODE CUBE_RESPONSE_TABLE CUBE_TURN_SCRIPT CUBE_CALIBRATION_OUTPUT
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
script=out/trans/transgraph_large_test.csv
export CUBE_TURN=1
unset CUBE_EVENT_FIT CUBE_SPIKE_WEIGHTS CUBE_SPIKE_PACK CUBE_SILENCE_PREVIOUS
run() (
  local tag=$1
  export CUBE_EVENT_RESET=$3
  if [[ "$2" == separate ]]; then
    export CUBE_TURN_MAP=turn25/maps.bin
  else
    export CUBE_SPIKE_WEIGHTS=$2 CUBE_SPIKE_PACK=${4:-0} CUBE_BLIND_TURN=${5:-0} CUBE_SILENCE_PREVIOUS=${6:-0}
  fi
  "$net" pure-probe out/mixed "$tag" "$moves" "$roots" >>sp-probe.log 2>&1
  CUBE_TURN_SCRIPT="$script" "$net" pure-path-eval out/mixed "$tag" >>sp-script.log 2>&1
  "$net" pure-path-eval out/mixed "$tag"
)
local_fit=spike25/plasticity/weights.bin
task_fit=out/task/weights.bin
wire_fit=${CUBE_WIRE_FIT:-$local_fit}
#                synapses    reset pack blind mute
run external     separate      1
run internal     "$local_fit"  1
run packed       "$wire_fit"   1    1
run external_mem separate      0
run packed_mem   "$wire_fit"   0    1
run blind        "$wire_fit"   1    1    1
run silenced     "$wire_fit"   1    1    0    1
run task         "$task_fit"   1
run task_mem     "$task_fit"   0
run top          out/task/top.bin 1 1
