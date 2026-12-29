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
run() (
  local arm=$1 tag=$2
  export CUBE_TURN=$3 CUBE_TURN_TRACE=$4 CUBE_EVENT_RESET=$5 CUBE_BLIND_TURN=$6 CUBE_CLEAR_TRACE=$7
  if [[ "$8" == relay ]]; then export CUBE_TURN_MAP=maps.bin; fi
  if [[ "${9:-}" == lut ]]; then
    export CUBE_LOCAL_SKIP=1 CUBE_RESPONSE_MODE=only CUBE_RESPONSE_TABLE=curves/counts.bin
  fi
  "$net" pure-probe "out/$arm" "$tag" "$moves" "$roots" >>turnprobe.log 2>&1
  CUBE_TURN_SCRIPT="$script" "$net" pure-path-eval "out/$arm" "$tag" >>turnscript.log 2>&1
  "$net" pure-path-eval "out/$arm" "$tag"
)
CUBE_GRAPH=1 "$net" pure-frontier out/trans transformer
#  checkpoint  output       turn trace reset blind clear  source
run mixed      colors         0 0 1 0 0 none
run mixed      colors_mem     0 0 0 0 0 none
run turnraw    raw            1 0 0 0 0 none
run turnraw    raw_reset      1 0 1 0 0 none
run turnraw    raw_blind      1 0 0 1 0 none
run mixed      relay          1 0 1 0 0 relay
run mixed      relay_mem      1 0 0 0 0 relay
run mixed      relay_blind    1 0 1 1 0 relay
run mixed      colors_lut     0 0 1 0 0 none lut
run mixed      relay_lut      1 0 1 0 0 relay lut
run turntrace  trace          1 1 0 0 0 none
run turntrace  trace_reset    1 1 1 0 0 none
run turntrace  trace_clear    1 1 0 0 1 none
run turntrace  trace_blind    1 1 0 1 0 none
