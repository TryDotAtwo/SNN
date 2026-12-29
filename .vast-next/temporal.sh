set -euo pipefail
cd /root
arm=$1
trap 'echo $? > pipeline.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf temporal-src.tgz
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break; done
fi
mkdir -p out
(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version; rustc --version; lscpu | grep "Model name"; df -h /root; free -h) >out/host.txt
grep -q "8.9" out/host.txt
export CUBE_RANK_WEIGHT=0 CUBE_AUX_WEIGHT=0 SHD_CUBE_SHIFT=0
case "$arm" in
 rank) export CUBE_RANK_WEIGHT=0.5 ;;
 aux) export CUBE_AUX_WEIGHT=0.3 ;;
 joint) export CUBE_RANK_WEIGHT=0.5 CUBE_AUX_WEIGHT=0.3 ;;
 shift) export SHD_CUBE_SHIFT=1 ;;
 *) exit 2 ;;
esac
bash training/beam/build_cube_batch.sh train >compile.log 2>&1 &
tp=$!
if [[ $arm == rank || $arm == shift ]]; then
  SHD_CUBE_FAST_INFER=1 CUBE_EARLY=0 CUBE_UNROLL=1 bash training/beam/build_cube_batch.sh front >front.log 2>&1 &
  fp=$!
fi
wait "$tp"
export CUBE_COPIES=2 CUBE_MMA_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 CUBE_CREDIT=local
timeout 780s cube-train/run pure-batch "out/$arm" >out/train.log 2>&1
if [[ -n ${fp:-} ]]; then wait "$fp"; fi
tar czf "$arm.tgz" "out/$arm"/{final.io,final.f32le,epochs.csv} out/{train.log,host.txt}
if [[ $arm == rank ]]; then
  CUBE_RANK_WEIGHT=0.5 cube-front/run pure-big-fit out/transrank >out/transrank.log 2>&1
fi
echo DONE
