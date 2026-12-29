set -euo pipefail
trap 'echo $? > eval.exit' EXIT
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
tar xf eval.tgz
until test -f pure.exit; do sleep 3; done
test "$(cat pure.exit)" = 0
bash training/beam/build_cube_pure.sh
./cube-build/cube_pure pure-direct pure
./cube-build/cube_pure pure-eval pure snn
./cube-build/cube_pure pure-probe pure
rustc --edition=2021 -O training/beam/cube_weight_stats.rs -o cube-build/weights
./cube-build/weights pure/initial.f32le pure/final.f32le > pure/weights.csv
rustc --edition=2021 -O -C target-cpu=native training/beam/cube_spike_probe.rs -o cube-build/probe
./cube-build/probe pure/spikes.bin > pure/probes.csv 2> pure/probe_stats.txt
cp pure.log pure/
tar czf csv.tgz pure/*.csv pure/*.txt pure/pure.log
tar czf snn.tgz pure/final.f32le pure/final.io pure/transformer10.bin
stat --format=%s csv.tgz snn.tgz
