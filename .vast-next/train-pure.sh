set -euo pipefail
trap 'echo $? > pure.exit' EXIT
mkdir -p pure
tar xf pure.tgz
until test -f setup.exit; do sleep 2; done
test "$(cat setup.exit)" = 0
nvidia-smi --query-gpu=name,driver_version --format=csv > pure/gpu.csv
lscpu | grep 'Model name:' > pure/cpu.txt
timeout 1560s bash training/beam/build_cube_pure.sh "$1" pure
