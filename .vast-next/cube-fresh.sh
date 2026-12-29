set -euo pipefail
trap 'echo $? > run.exit' EXIT
tar xf cube-run.tgz
out=results/beam/cube3/fresh_validation
until test -f setup.exit; do sleep 3; done
test "$(cat setup.exit)" = 0
timeout 400s bash training/beam/build_cube.sh train-next "$out" results/beam/topspin8/cayley_transformer_dense25/hybrid/hybrid_snn.f32le
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
lscpu | grep 'Model name:' > "$out/cpu.txt"
cp run.log "$out/run.log"
tar czf result.tgz "$out"
