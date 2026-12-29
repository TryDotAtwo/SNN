set -euo pipefail
cd /root
trap 'echo $? >paired.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
test "$(cat pipeline.exit)" = 0
tar xf shift.tgz out/shift
cp cube_frontier.rs training/beam/
bash training/beam/build_cube_batch.sh front rust >replay-build.log 2>&1
export CUBE_QUEUE=1
for pair in "out/local base" "matchcore trans" "out/rank rank" "out/transrank transrank"; do
  set -- $pair
  cube-front/run pure-frontier "$1" "$2"
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
done
shifted/cube-front/run pure-frontier out/shift shift
swap/cube-front/run pure-frontier out/shift swap
CUBE_REPLAY_TRACE=out/local/base_trace.csv cube-front/run pure-frontier out/local base
CUBE_REPLAY_TRACE=out/local/base_trace.csv cube-front/run pure-frontier matchcore trans
echo DONE
