set -euo pipefail
cd /root/react
trap 'echo $? > localbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
net=cube-front/run
mkdir -p panel
tar xf moves.tgz -C panel
tar xf ev-control.tgz
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
measure() {
  local arm=$1 name=$2
  export CUBE_LOCAL_MODE=$3 CUBE_LOCAL_SKIP=$4 CUBE_EVENT_RESET=$5
  "$net" pure-probe "out/$arm" "$name" "$moves" "$roots" >>probe.log 2>&1
  "$net" pure-path-eval "out/$arm" "$name"
}
for i in {1..210};do test -f pipeline.exit && break;sleep 3;done
test "$(cat pipeline.exit)" = 0
date -u
CUBE_GRAPH=1 CUBE_PATH_MODE=trans "$net" pure-probe out/trans transgraph "$moves" "$roots" >>probe.log 2>&1
CUBE_GRAPH=1 "$net" pure-frontier out/trans transgraph
measure mixed dense_mem 0 0 0
measure mixed dense_reset 0 0 1
measure lpatch patch_full 1 0 0
measure lpatch patch_skip 1 1 0
measure lpatch patch_reset 1 1 1
measure lpatch patch_allreset 1 0 1
for i in {1..126};do test -e lhybrid.tgz && break;sleep 3;done
tar xf lhybrid.tgz out/lhybrid
measure lhybrid hybrid_full 2 0 0
measure lhybrid hybrid_skip 2 1 0
measure lhybrid hybrid_reset 2 1 1
measure lhybrid hybrid_allreset 2 0 1
date -u
tar czf loc-paired.tgz out/*/*_summary.csv out/*/*_test.csv out/*/*_probe.csv out/*/*_probe.time.csv out/*/*_work.csv localbench.log probe.log
echo BENCH_DONE
