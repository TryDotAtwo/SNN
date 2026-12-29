set -euo pipefail
mkdir -p /root/react
cd /root/react
trap 'echo $? > setup.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
tar xf ../route-src.tgz;tar xf ../rr.tgz
nvidia-smi --query-gpu=name,uuid,driver_version,compute_cap,memory.total,power.limit --format=csv
bash training/shd/replay_paired_3070.sh download >data.log 2>&1 & loader=$!
(apt-get -o DPkg::Lock::Timeout=60 update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libhdf5-dev) >apt.log 2>&1 & apt=$!
if ! rustc --version; then
  curl --retry 4 --retry-all-errors -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
  chmod +x rustup-init
  for i in 1 2 3; do ./rustup-init -y --profile minimal && break;done
fi
wait "$loader"
wait "$apt"
for i in {1..150};do test -e copied && break;sleep 2;done
bash training/shd/replay_paired_3070.sh >replay.log 2>&1
