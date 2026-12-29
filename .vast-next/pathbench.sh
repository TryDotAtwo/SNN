set -euo pipefail
cd /root
trap 'echo $? > pathbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_QUEUE=1 CUBE_COPIES=2 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_CREDIT=local CUBE_GRAPH=0
for a in integral delta; do tar xf "$a.tgz" "out/$a"; done
(
 cd optimized
 tar xf ../path-rust.tgz
 SHD_CUBE_FAST_INFER=1 SHD_CUBE_PATH=0 bash training/beam/build_cube_batch.sh front rust
) >bench-build.log 2>&1
net=optimized/cube-front/run
CUBE_PATH_ORDER=1 "$net" pure-big-fit out/trans >out/trans.log 2>&1
for spec in "out/walk reset" "out/integral integral_reset"; do
  cube-front/run pure-frontier $spec
done
for mode in delta integral; do
  CUBE_PATH_MODE="$mode" cube-front/run pure-path-eval "out/$mode" "$mode"
done
"$net" pure-frontier out/walk fast
"$net" pure-frontier out/trans trans
CUBE_GRAPH=1 "$net" pure-frontier out/walk fastgraph
CUBE_GRAPH=1 "$net" pure-frontier out/trans transgraph
tar czf paired-path.tgz out/*/*_*.csv pathbench.log out/trans/{final.bin,epochs.csv} out/trans.log
echo BENCH_DONE
