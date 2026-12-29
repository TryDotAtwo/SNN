set -euo pipefail
cd /root/react
trap 'echo $? > curvebuild.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
export CUBE_EVENT_RESET=1 CUBE_LOCAL_SKIP=0 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off
rustc --edition 2021 -O training/beam/cube_response_curve.rs -o fitcurve
rustc --edition 2021 -O training/beam/cube_gate_energy.rs -o energy
./energy out/mixed/final.io curves
bash training/beam/build_cube_batch.sh front link >rebuild.log 2>&1
cube-front/run pure-path-calibrate out/mixed curves/cal.bin
./fitcurve curves/cal.bin curves/counts.bin
date -u
