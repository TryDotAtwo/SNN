set -euo pipefail
cd /root/react
trap 'echo $? > single.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH CUBE_QUEUE=1 CUBE_COPIES=2 CUBE_PROBE_POLICY=1
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
CUBE_PATH_MODE=trans CUBE_GRAPH=1 cube-front/run pure-probe out/trans transgraph "$moves" "$roots"
export CUBE_GRAPH=0 CUBE_EVENT_ONCE=1 CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_ONSET=0
# Remove only tick 10 and 20 pulses on non-roots. Hold the GPU schedule and weights.
for kind in packed cold; do
    if [[ "$kind" = packed ]];then net=pack/cube-front/run; export CUBE_EVENT_RESET=0;else net=cube-front/run;export CUBE_EVENT_RESET=1;fi
    name="trace_single_${kind}_25"
    "$net" pure-probe out/trace "$name" "$moves" "$roots"
    "$net" pure-path-eval out/trace "$name"
done
tar czf single.tgz out/trace/trace_single_*_summary.csv out/trace/trace_single_*_test.csv out/trace/trace_single_*_probe.csv out/trace/trace_single_*_probe.time.csv out/trans/transgraph_probe.csv out/trans/transgraph_probe.time.csv single.log
echo DONE
