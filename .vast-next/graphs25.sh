set -eu
cd /root
trap 'echo $? >graphs25.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_QUEUE=1 CUBE_GRAPH=1
SHD_CUBE_FAST_INFER=1 CUBE_EARLY=0 CUBE_UNROLL=1 bash training/beam/build_cube_batch.sh front link >graph-compile.log 2>&1
for pair in "out/local basegraph" "matchcore transgraph" "out/aux auxgraph" "out/transrank transrankgraph"; do
  set -- $pair
  cube-front/run pure-frontier "$1" "$2"
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
done
CUBE_REPLAY_TRACE=out/local/base_trace.csv cube-front/run pure-frontier out/local basegraph
CUBE_REPLAY_TRACE=out/local/base_trace.csv cube-front/run pure-frontier matchcore transgraph
tar czf graphres.tgz out/local/basegraph_*.csv out/aux/auxgraph_*.csv out/transrank/transrankgraph_*.csv matchcore/transgraph_*.csv
echo DONE
