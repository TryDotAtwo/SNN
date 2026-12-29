set -euo pipefail
mkdir -p /root/react; cd /root/react
task=$1
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz;tar xf ../research.tgz
mkdir -p out
bash training/shd/run_paired_events.sh "$task" fetch >out/fetch.log 2>&1 & data=$!
if [[ $task == speech ]]; then
    (apt-get -o DPkg::Lock::Timeout=60 update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libhdf5-dev) >out/apt.log 2>&1 & apt=$!
fi
if ! rustc --version; then
    curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
    chmod +x rustup-init
    for i in 1 2 3; do ./rustup-init -y --profile minimal && break;done
fi
(nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv; nvcc --version;rustc --version;lscpu|grep "Model name") >out/host.txt
export SHD_CUDA_ARCH=sm_89 SHD_INFERENCE_SCHEDULE=packed
export FITS_NEURONS=7168 FITS_FIRST_WIDTH=512 FITS_TILE_WIDTH=6656 FITS_ARCH=89
if [[ $task == speech ]];then export SNN_OUTPUT_CLASSES=20;else export SNN_OUTPUT_CLASSES=11;fi
bash training/shd/build_full.sh build beam-prepare >out/build.log 2>&1
bash training/shd/build_full.sh build >out/link.log 2>&1
bash training/shd/fits_build.sh fits >out/fits-build.log 2>&1
wait "$data"
if [[ -n ${apt:-} ]]; then wait "$apt";fi
bash training/shd/run_paired_events.sh "$task" reuse >out/paired.log 2>&1
tar czf "$task.tgz" out
