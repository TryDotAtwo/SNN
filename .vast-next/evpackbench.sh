set -euo pipefail
cd /root/react
trap 'echo $? > packbench.exit' EXIT
for i in {1..135}; do test -e evbench.exit && test -e pack.exit && break; sleep 3;done
test "$(cat evbench.exit)" = 0 && test "$(cat pack.exit)" = 0 || exit 3
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_RESET=0 CUBE_PATH_MODE=integral CUBE_EVENT_ONCE=0 CUBE_ONSET=0
net=pack/cube-front/run
for m in trace onset; do
  if [[ $m = onset ]];then export CUBE_ONSET=0.5; fi
  for k in 5 10 15 25;do
    export CUBE_EVENT_TICKS=$k
    name="${m}_packed_$k"
    "$net" pure-probe "out/$m" "$name" panel/changes.csv panel/out/integral/integral_test.csv
    "$net" pure-path-eval "out/$m" "$name"
  done
done
tar czf packed-meas.tgz out/*/*_packed_*_summary.csv out/*/*_packed_*_test.csv out/*/*_packed_*_probe.csv out/*/*_packed_*_probe.time.csv packbench.log
echo PACK_DONE
