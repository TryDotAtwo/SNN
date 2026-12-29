set -euo pipefail
cd /root/react/transformer
trap 'echo $? > tval.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
if ! test -f cube-front/validation; then
  rustc --edition=2021 training/beam/scale/wide.rs -o widegen
  ./widegen
  rustc --edition 2021 -O --cfg native_snn --cfg pure_cube --cfg cube_path --cfg cube_frontier --cfg cube_gpu_io --cfg matched_cube -L native=cube-front -l dylib=shd_cuda -l dylib=cube_big -C 'link-arg=-Wl,-rpath,$ORIGIN' training/beam/cube_pilot.rs -o cube-front/validation
fi
export CUBE_GRAPH=1 CUBE_WIDTH=8
mkdir -p out/sweep
for epoch in 1 2 4 6 8 10 12 16 20 24;do
   cube-front/validation pure-frontier out/trans/e$epoch "trans_v${epoch}_w8"
   cp out/trans/e$epoch/*_w8_*.csv out/sweep/
done
tar czf transval.tgz out/sweep out/trans-host.txt
date -u
