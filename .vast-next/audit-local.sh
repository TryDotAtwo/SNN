set -euo pipefail
cd /root/react
trap 'echo $? > /root/react/audit.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1 CUBE_GRAPH=0 CUBE_PROBE_POLICY=1
export CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral CUBE_LOCAL_AUDIT=1 CUBE_LOCAL_SKIP=1
export SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1
cd compact
cp ../cube_path_driver.cuh training/shd/cube_path_driver.cuh
bash training/beam/build_cube_batch.sh front link >auditbuild.log 2>&1
cd ..
CUBE_LOCAL_MODE=1 CUBE_EVENT_RESET=0 compact/cube-front/run pure-path-eval out/lpatch audit_patch
CUBE_LOCAL_MODE=2 CUBE_EVENT_RESET=1 compact/cube-front/run pure-path-eval out/lhybrid audit_hybrid
