set -euo pipefail
cd /root
trap 'echo $? > front.exit' EXIT
test -e fine/final.io || tar xf batch-weights.tgz
b=cube-front/run
$b pure-gpu-eval fine single
CUBE_COPIES=1 $b pure-frontier fine layer
CUBE_COPIES=2 $b pure-frontier fine pair
$b pure-big-eval matchcore
$b pure-frontier matchcore trans_layer
echo Complete
