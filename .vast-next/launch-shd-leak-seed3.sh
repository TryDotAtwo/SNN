#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-leak
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
mkdir -p inputs source results
printf '%s\n' '16fb2d44d5fa35f8e453c120fe8d65e759e9a7cd2d242b8ea47ecd7d1ef358a7  shd-leak-source.tar.gz' | sha256sum -c -
tar -xzf shd-leak-source.tar.gz -C source

download() {
    local file="inputs/shd_$1.h5.gz"
    if [[ ! -s "$file" ]]; then
        curl --fail --silent --show-error --location --retry 4 --max-time 180 \
            "https://zenkelab.org/datasets/shd/shd_$1.h5.gz" --output "$file.pending"
        printf '%s  %s\n' "$2" "$file.pending" | md5sum -c -
        mv "$file.pending" "$file"
    fi
}
download train d47c9825dee33347913e8ce0f2be08b0 >results/download-train.log 2>&1 &
train_download=$!
download test 3062a80ec0c5719404d5b02e166543b1 >results/download-test.log 2>&1 &
test_download=$!

if [[ $(rustc --version 2>/dev/null || true) != 'rustc 1.91.1 ('* ]]; then
    curl --proto '=https' --tlsv1.2 --fail --silent --show-error https://sh.rustup.rs | \
        timeout 240 sh -s -- -y --profile minimal --default-toolchain 1.91.1
fi
rustc --version
wait "$train_download"
wait "$test_download"
SHD_FIRST_SEED=3 SHD_LAST_SEED=3 bash gpu-shd-leak.sh build
SHD_FIRST_SEED=3 SHD_LAST_SEED=3 bash gpu-shd-leak.sh run 20
