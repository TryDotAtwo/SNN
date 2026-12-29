set -euo pipefail
cd /root
for i in {1..35}; do test -f pipeline.exit && break; sleep 3; done
test "$(cat pipeline.exit)" = 0
trap 'echo $? > segbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_CREDIT=local

tar xf seg-control.tgz
tar xf bp25-integral.tgz out/integral
mkdir -p probe
tar xf moves.tgz -C probe
roots=probe/out/integral/integral_test.csv
net=cube-front/run
for arm in cuts; do
  CUBE_PATH_MODE=integral "$net" pure-path-eval "out/$arm" "$arm"
  "$net" pure-frontier "out/$arm" "${arm}_reset"
done
CUBE_PATH_MODE=integral "$net" pure-path-eval out/integral whole
"$net" pure-frontier out/walk reset
"$net" pure-frontier out/trans trans
for arm in cuts; do
  CUBE_PATH_MODE=integral "$net" pure-probe "out/$arm" "$arm" probe/changes.csv "$roots"
  CUBE_PATH_MODE=reset "$net" pure-probe "out/$arm" "${arm}_reset" probe/changes.csv "$roots"
done
echo WAIT_MIXED
for i in {1..180}; do test -f mixed.tgz && break; sleep 3; done
tar xf mixed.tgz out/mixed
CUBE_PATH_MODE=integral "$net" pure-path-eval out/mixed mixed
"$net" pure-frontier out/mixed mixed_reset
CUBE_PATH_MODE=integral "$net" pure-probe out/mixed mixed probe/changes.csv "$roots"
CUBE_PATH_MODE=reset "$net" pure-probe out/mixed mixed_reset probe/changes.csv "$roots"
tar czf paired-seg.tgz out/*/*_*.csv segbench.log
echo BENCH_DONE
