set -euo pipefail
mkdir -p /root/react
cd /root/react
arm=$1
trap 'echo $? > pipeline.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export SHD_CUBE_PATH=1 CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
export CUBE_QUEUE=1 CUBE_UNROLL=1 CUBE_EARLY=0
export CUBE_AUX_WEIGHT=0 CUBE_LOCAL_CACHE=1 CUBE_SEGMENTS=mixed CUBE_PATH_MODE=integral
mkdir -p "out/$arm"
export CUBE_ROUTE_FILE="out/$arm/final.gate"
case "$arm" in
 gate32) export CUBE_ROUTE=learn CUBE_ROUTE_K=32
    SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 & fp=$! ;;
 gate23) export CUBE_ROUTE=learn CUBE_ROUTE_K=23 ;;
 frozen32) export CUBE_ROUTE=frozen CUBE_ROUTE_K=32 ;;
 catalog32|catalog36|shuffle32|shuffle36) export CUBE_LOCAL_MODE=$arm ;;
 *) exit 2 ;;
esac
bash training/beam/build_cube_batch.sh train >compile.log 2>&1
timeout 1100s cube-train/run pure-path-fit "out/$arm" >out/train.log 2>&1
tar czf "$arm.tgz" "out/$arm"/final.* "out/$arm"/epochs.csv out/{train.log,host.txt}
if [[ "$arm" == gate32 ]]; then wait "$fp"; fi
echo DONE
