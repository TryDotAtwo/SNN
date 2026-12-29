set -euo pipefail
cd /root
trap 'echo $? > segbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_CREDIT=local
tar xf mixed.tgz out/mixed
tar xf seg-control.tgz
tar xf bp25-integral.tgz out/integral
mkdir -p probe
tar xf moves.tgz -C probe
roots=probe/out/integral/integral_test.csv
net=cube-front/run
for arm in cuts mixed; do
  CUBE_PATH_MODE=integral "$net" pure-path-eval "out/$arm" "$arm"
  "$net" pure-frontier "out/$arm" "${arm}_reset"
done
CUBE_PATH_MODE=integral "$net" pure-path-eval out/integral whole
"$net" pure-frontier out/walk reset
"$net" pure-frontier out/trans trans
for arm in cuts mixed; do
  CUBE_PATH_MODE=integral "$net" pure-probe "out/$arm" "$arm" probe/changes.csv "$roots"
  CUBE_PATH_MODE=reset "$net" pure-probe "out/$arm" "${arm}_reset" probe/changes.csv "$roots"
done
tar czf paired-seg.tgz out/*/*_*.csv segbench.log
echo BENCH_DONE
