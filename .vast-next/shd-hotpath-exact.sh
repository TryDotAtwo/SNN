#!/usr/bin/env bash
set -euo pipefail
cd /root/shd-hotpath
driver=$PWD/driver.sh

[[ -f factors.ready ]]
tr -d '\r' <inputs/exact.sha256 | sha256sum -c - >results/exact.log
tar -xzf inputs/exact.tar.gz -C source
export SHD_INFERENCE_LINK_BASE=$PWD/variants/link-support

env -u SHD_INFERENCE_LINK_BASE SHD_INFERENCE_EXTERNAL=pair bash "$driver" compile pair & first=$!
SHD_INFERENCE_EXTERNAL=prefetch SHD_INFERENCE_STATE=packed-prefetch bash "$driver" compile packed-prefetch & second=$!
SHD_INFERENCE_STATE=reload-dynamics bash "$driver" compile reload-dynamics & third=$!
wait "$first" || true
wait "$second" || true
wait "$third" || true
SHD_INFERENCE_STATE=outline bash "$driver" compile outline || true
for name in pair packed-prefetch; do
    if [[ -x variants/$name/shd_train_full ]]; then
        bash "$driver" bench "$name"
    fi
done
touch exact.ready
