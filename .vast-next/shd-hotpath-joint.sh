#!/usr/bin/env bash
set -euo pipefail
cd /root/shd-hotpath

gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ $gpu == GPU-43612ad2-94d1-e643-72d9-d69f654355d2 ]]
[[ -x variants/pair-bias/shd_train_full ]]
tr -d '\r' <inputs/joint-dynamics.sha256 | sha256sum -c - >results/joint-inputs.log
tar -xzf inputs/joint-dynamics.tar.gz -C source

# Both arms consume packed SHD input, use the same launch geometry and keep
# the trained readout. The diagnostic changes only recurrent dynamics.
env -u SHD_INFERENCE_LINK_BASE \
    SHD_INFERENCE_SCHEDULE=compact SHD_INFERENCE_EXTERNAL=pair SHD_INFERENCE_STATE=bias-cache \
    SHD_INFERENCE_PARAMETER_ABLATION=3 SHD_INFERENCE_ADAPTATION_ABLATION=2 \
    SHD_INFERENCE_HARD_RESET_ABLATION=1 bash driver.sh compile joint-disabled

nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/joint-device.csv
bash driver.sh bench pair-bias joint-full
bash driver.sh bench joint-disabled joint-bare
cmp results/joint-full/benchmark_examples.csv results/joint-bare/benchmark_examples.csv

tar -czf joint-dynamics-results.tar.gz results/joint-full results/joint-bare \
    results/joint-full.log results/joint-bare.log results/joint-inputs.log results/joint-device.csv \
    results/build-pair-bias.log results/build-joint-disabled.log results/link-joint-disabled.log
sha256sum joint-dynamics-results.tar.gz >joint-dynamics-results.SHA256
touch joint-dynamics.ready
