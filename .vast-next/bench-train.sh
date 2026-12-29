set -euo pipefail
cd /root
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
mkdir -p report
trap 'echo $? > train.exit' EXIT
b=cube-train/run
CUBE_STEPS=1 CUBE_COMPARE_GRAD=1 SHD_CUBE_FAST_BACKWARD=1 $b pure-fit tmp-grad >report/check.log 2>&1
CUBE_TRAIN_PROFILE=1 CUBE_STEPS=10 SHD_CUBE_FAST_BACKWARD=0 $b pure-fit tmp-profile >report/profile.log 2>&1
export CUBE_STEPS=64
SHD_CUBE_FAST_BACKWARD=0 $b pure-fit tmp-serial >report/serial.log 2>&1
CUBE_COPIES=1 SHD_CUBE_FAST_BACKWARD=0 $b pure-batch train-gpu >report/gpu.log 2>&1
CUBE_COPIES=2 SHD_CUBE_FAST_BACKWARD=0 $b pure-batch train-pairs >report/pair.log 2>&1
CUBE_COPIES=2 SHD_CUBE_FAST_BACKWARD=1 $b pure-batch train-fused >report/fused.log 2>&1
CUBE_TRAIN_PROFILE=1 CUBE_STEPS=10 SHD_CUBE_FAST_BACKWARD=1 $b pure-fit tmp-profile >report/profile-fused.log 2>&1
echo Complete
