#!/usr/bin/env bash
# Run from the project root after building the packed, 25-tick event kernel.
set -euo pipefail
run="$PWD/cube-front/run"
cd "${1:-.}"
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_GRAPH=0 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
export CUBE_ROUTE_PANEL=large CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0
unset CUBE_TURN_TRACE CUBE_TURN_MAP CUBE_EVENT_FIT CUBE_EVENT_JOINT CUBE_BLIND_TURN CUBE_TURN_SCRIPT
unset CUBE_SILENCE_PREVIOUS CUBE_RESPONSE_TABLE CUBE_RESPONSE_MODE CUBE_ONSET CUBE_EVENT_ONCE
unset CUBE_EVENT_MASKS CUBE_LOCAL_AUDIT CUBE_EVENT_BLOCKS CUBE_EVENT_SCHEDULE CUBE_EVENT_RESET CUBE_SPIKE_WEIGHTS CUBE_SPIKE_PACK CUBE_TURN
snn() (
    export CUBE_EVENT_RESET=0 CUBE_TURN=1 CUBE_SPIKE_PACK=1 CUBE_SPIKE_WEIGHTS=out/joint/perm.bin
    if [[ $2 != 0 ]]; then export CUBE_EVENT_BLOCKS=$2 CUBE_EVENT_SCHEDULE=${3:-move}; fi
    if [[ $1 == move05 ]]; then export CUBE_LOCAL_AUDIT=1; fi
    "$run" pure-path-eval out/joint "$1"
)
snn base 0
snn all46 46
snn move05 5
snn move09 9
snn fixed09 9 fixed
snn move16 16
snn move23 23
snn move32 32
snn move40 40
CUBE_GRAPH=1 "$run" pure-frontier out/trans transformer
