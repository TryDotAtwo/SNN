#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUDA_ARCH=sm_86 SHD_CUBE_PATH=1 CUBE_COPIES=1 CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_PATH_MODE=integral CUBE_EVENT_TICKS=25 CUBE_LOCAL_MODE=0 CUBE_ROUTE=off CUBE_LOCAL_SKIP=0

[[ -f .cube-experiment-copy && -s out/hard18.csv && ! -f match.exit ]]
rustc --edition=2021 width.rs -o width.large
(
 cd extended
 sed -i 's/1\.\.=4096/1..=16384/g' training/beam/cube_pilot.rs
 grep -q "1\.\.=16384" training/beam/cube_pilot.rs
 rustc --edition 2021 -O --cfg native_snn --cfg pure_cube --cfg cube_path --cfg cube_frontier --cfg cube_gpu_io --cfg matched_cube -L native=../wide/cube-front -l dylib=shd_cuda -l dylib=cube_big -C 'link-arg=-Wl,-rpath,$ORIGIN' training/beam/cube_pilot.rs -o ../wide/cube-front/long.large
)
ln wide/cube-front/long wide/cube-front/long.4096
ln width width.4096
mv -f wide/cube-front/long.large wide/cube-front/long
mv -f width.large width
date -u
