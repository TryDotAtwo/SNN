#!/usr/bin/env bash
# From repository root, after building cube-front with the flags in CUBE_ROUTING.md.
# bash training/beam/replay_cube_response.sh NEW_DIR large [fit]
set -euo pipefail
[[ $# -ge 2 && $# -le 3 && ( "$2" == large || "$2" == curves ) ]] || exit 2
[[ ${3:-saved} == saved || ${3:-saved} == fit ]] || exit 2
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cube=results/beam/cube3
mkdir -- "$1"
d=$(cd -- "$1" && pwd -P)
p=$d/paired
mkdir -p "$p"/{out/mixed,out/trans,curves} "$d/bin"
cp "$cube/segments25/mixed/out/mixed/"final.{io,f32le} "$p/out/mixed/"
cp "$cube/path25/paired/out/trans/final.bin" "$p/out/trans/"
ln -s "$PWD/$cube/path25/paired" "$p/panel"
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_EVENT_RESET=1
export CUBE_LOCAL_MODE=0 CUBE_LOCAL_SKIP=0 CUBE_ROUTE=off
unset CUBE_ONSET CUBE_EVENT_ONCE CUBE_CALIBRATION_OUTPUT CUBE_RESPONSE_TABLE CUBE_RESPONSE_MODE
unset CUBE_LOCAL_AUDIT CUBE_CHANGE_ROOTS CUBE_COMPARE_ENDPOINTS CUBE_REPLAY_TRACE
if [[ ${3:-saved} == fit ]]; then
    rustc --edition=2021 -O training/beam/cube_gate_energy.rs -o "$d/bin/energy"
    rustc --edition=2021 -O training/beam/cube_response_curve.rs -o "$d/bin/fitcurve"
    "$d/bin/energy" "$p/out/mixed/final.io" "$p/curves"
    cube-front/run pure-path-calibrate "$p/out/mixed" "$d/cal.bin"
    CUBE_LINEAR_TABLE="$p/curves/linear.bin" "$d/bin/fitcurve" "$d/cal.bin" "$p/curves/counts.bin"
else
    cp "$cube/route25/large/paired/curves/"* "$p/curves/"
fi
bash "training/beam/eval_cube_$2.sh" "$p"
for tool in cube_route_results cube_move_report cube_curve_compare; do
    rustc --edition=2021 -O "training/beam/$tool.rs" -o "$d/bin/$tool"
done
"$d/bin/cube_route_results" "$d"
"$d/bin/cube_move_report" "$p"/out/*/*_probe.csv >"$d/response.csv"
"$d/bin/cube_curve_compare" "$d"
