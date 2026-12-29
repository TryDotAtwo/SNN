#!/usr/bin/env bash
# Run from repo root with the inference binary and checkpoint directories staged.
set -euo pipefail
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_EVENT_RESET=1 CUBE_LOCAL_MODE=0
export CUBE_ROUTE_PANEL=curve
net="$PWD/cube-front/run"
cd "${1:?directory with out/mixed, out/trans, curves, panel}"
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
measure() {
    local name=$1 k=$2 policy=$3 response=$4
    unset CUBE_RESPONSE_TABLE CUBE_RESPONSE_MODE CUBE_ROUTE_FILE
    export CUBE_ROUTE_K="$k" CUBE_ROUTE="$policy" CUBE_LOCAL_SKIP=1
    if [[ "$k" == 46 ]]; then export CUBE_LOCAL_SKIP=0
    elif [[ "$k" != 0 ]]; then export CUBE_ROUTE_FILE="curves/energy$k.gate"
    fi
    if [[ "$response" != hold ]]; then
        export CUBE_RESPONSE_TABLE=curves/counts.bin CUBE_RESPONSE_MODE="$response"
    fi
    "$net" pure-probe out/mixed "$name" "$moves" "$roots" >>curve-probe.log 2>&1
    "$net" pure-path-eval out/mixed "${name}_curve"
}
CUBE_GRAPH=1 CUBE_PATH_MODE=trans "$net" pure-probe out/trans transgraph "$moves" "$roots" >>curve-probe.log 2>&1
CUBE_GRAPH=1 "$net" pure-frontier out/trans transgraph_curve
measure dense_reset 46 off hold
measure table_only 0 off only
measure root_delta 0 off root
for k in 32 23 12; do
    for mode in hold replace delta damped; do
        measure "static${k}_$mode" "$k" static "$mode"
    done
    measure "event${k}_replace" "$k" frozen replace
done
