set -eu
cd /root
trap 'echo $? >bench.exit' EXIT
tar xf batch-weights.tgz
until test -f pipeline.exit && test -f base.done; do sleep 2; done
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1
CUBE_STEPS=64 CUBE_CREDIT=local cube-train/run pure-batch scratch >out/local64.log 2>&1
CUBE_STEPS=64 CUBE_CORE_SAMPLES=8 CUBE_DRIVE_CV=1 cube-train/run pure-batch scratch >out/eight64.log 2>&1
for pair in 'base original' 'cube-front fast' 'cube-front queued' 'cube-front trans'; do
  set -- $pair
  dir=fine; queue=0
  if [[ $2 == trans ]]; then dir=matchcore; fi
  if [[ $2 == queued ]]; then queue=1; fi
  CUBE_QUEUE=$queue "$1/run" pure-frontier "$dir" "$2"
  nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv
done
echo DONE
