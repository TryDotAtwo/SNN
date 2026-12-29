set -euo pipefail
cd /root/react
trap 'echo $? > evbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0
export SHD_CUBE_PATH=1 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
export CUBE_PROBE_POLICY=1
net=cube-front/run
mkdir -p panel
tar xf moves.tgz -C panel
tar xf ev-control.tgz
moves=panel/changes.csv
roots=panel/out/integral/integral_test.csv
one_model() {
  local arm=$1 k state name
  for k in 5 10 15 25; do
    export CUBE_EVENT_TICKS=$k
    for state in mem cold; do
      name="${arm}_${state}_$k"
      export CUBE_EVENT_RESET=0
      if [[ "$state" == cold ]];then export CUBE_EVENT_RESET=1;fi
      "$net" pure-probe "out/$arm" "$name" "$moves" "$roots" >>probe.log 2>&1
      "$net" pure-path-eval "out/$arm" "$name"
    done
  done
}
for i in {1..120}; do test -e pipeline.exit && break; sleep 2; done
test "$(cat pipeline.exit)" = 0
date -u
if ! test -e onset.tgz;then
  echo training-onset
  CUBE_SEGMENTS=mixed CUBE_AUX_WEIGHT=0.6 CUBE_PATH_MODE=integral CUBE_ONSET=0.5 timeout 600s cube-train/run pure-path-fit out/onset >out/onset.log 2>&1
  tar czf onset.tmp out/onset/{final.io,final.f32le,epochs.csv} out/{onset.log,host.txt}
  mv onset.tmp onset.tgz
fi
echo timing-start
date -u
CUBE_PATH_MODE=trans "$net" pure-probe out/trans trans "$moves" "$roots" >>probe.log 2>&1
"$net" pure-frontier out/trans trans
CUBE_PATH_MODE=reset "$net" pure-probe out/mixed mixed "$moves" "$roots" >>probe.log 2>&1
test "$(cat opt.exit)" = 0
for m in mixed trace onset;do
   opt/cube-front/run pure-frontier "out/$m" "${m}_fast"
   CUBE_GRAPH=1 opt/cube-front/run pure-frontier "out/$m" "${m}_graph"
done
CUBE_GRAPH=1 opt/cube-front/run pure-frontier out/trans transgraph
export CUBE_PATH_MODE=integral CUBE_ONSET=0 CUBE_EVENT_ONCE=0
one_model trace
export CUBE_ONSET=0.5
one_model onset
for i in {1..150};do test -e impulse.tgz && break; sleep 2;done
tar xf impulse.tgz out/impulse
export CUBE_PATH_MODE=delta CUBE_ONSET=0 CUBE_EVENT_ONCE=1
one_model impulse
date -u
tar czf evpaired.tgz out/*/*_summary.csv out/*/*_test.csv out/*/*_probe.csv out/*/*_probe.time.csv evbench.log probe.log
echo BENCH_DONE
