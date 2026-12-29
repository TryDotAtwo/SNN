set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > joint.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
tar xf ../joint-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=full
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0

export CUBE_AUX_WEIGHT=0 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral CUBE_TURN=1


export SHD_CUBE_EVENT_TRAIN=1 CUBE_EVENT_JOINT=1 CUBE_EVENT_OUTPUT=out/$arm/weights.bin
export CUBE_NEXT_WEIGHT=0 CUBE_EPOCHS=10 CUBE_CORE_SAMPLES=32
if [[ $arm == joint ]]; then export CUBE_NEXT_WEIGHT=1; fi
date -u
mkdir -p out/$arm
SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 SHD_CUBE_EVENT_CELLS=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 & fp=$!
rustc --edition=2021 -O training/beam/cube_spike_project.rs -o project
bash training/beam/build_cube_batch.sh train >train.log 2>&1
date -u
timeout 900s cube-train/run pure-path-fit out/$arm >out/fit.log 2>&1
date -u
./project out/$arm/weights.bin out/$arm/top.bin out/$arm/perm.bin
ls -lh out/$arm/
tar czf $arm-fit.tgz out/host.txt out/fit.log out/$arm/{epochs.csv,final.io,final.f32le,weights.bin,top.bin,perm.bin}
wait "$fp"
date -u
