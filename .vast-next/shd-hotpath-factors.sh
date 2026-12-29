#!/usr/bin/env bash
set -euo pipefail
cd /root/shd-hotpath
driver=$PWD/driver.sh

[[ -f sweep.ready ]]
tr -d '\r' <inputs/factors.sha256 | sha256sum -c - >results/factors.log
tar -xzf inputs/factors.tar.gz -C source
export SHD_INFERENCE_LINK_BASE=$PWD/variants/link-support

compile() {
    local name=$1
    shift
    env "$@" bash "$driver" compile "$name"
}

compile fixed-threshold SHD_INFERENCE_PARAMETER_ABLATION=1 & first=$!
compile fixed-leak SHD_INFERENCE_PARAMETER_ABLATION=2 & second=$!
compile no-adaptation SHD_INFERENCE_ADAPTATION_ABLATION=1 & third=$!
wait "$first"
wait "$second"
wait "$third"
for name in fixed-threshold fixed-leak no-adaptation; do
    bash "$driver" bench "$name"
done

compile reguse2 SHD_INFERENCE_REG_USAGE=2 & first=$!
compile ptxas-o2 SHD_INFERENCE_PTXAS_OPT=2 & second=$!
compile ldmatrix SHD_INFERENCE_LDMATRIX=1 & third=$!
wait "$first" || true
wait "$second" || true
wait "$third" || true
compile v2 SHD_INFERENCE_CUDA_WEIGHT_VECTOR=2 || true
touch factors.ready
