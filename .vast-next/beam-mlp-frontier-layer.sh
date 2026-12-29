#!/usr/bin/env bash
set -euo pipefail

trap 'status=$?; printf "%s\n" "$status" > run.exit' EXIT
export PATH="/usr/local/cargo/bin:$PATH"
export RUSTUP_HOME="${RUSTUP_HOME:-/usr/local/rustup}"
mkdir -p build cayley-output
{
    rustc --version
    printf 'cpus='; nproc
    sed -n '/^model name[[:space:]]*:/ { s/^[^:]*:[[:space:]]*/cpu=/; p; q; }' /proc/cpuinfo
} > cayley-output/host.txt
rustc --edition 2021 -O -C target-cpu=native training/beam/mlp_control.rs -o build/mlp_control
case ${1:-dense} in
    dense)
        timeout -k 15s 900s ./build/mlp_control --frontier-layer cayley-output
        ;;
    shared)
        for arm in shared-local shared-context; do
            printf '\nRunning %s\n' "$arm"
            timeout -k 15s 900s ./build/mlp_control --frontier-layer "cayley-output/$arm" "$arm"
        done
        printf 'arm,%s\n' "$(head -n 1 cayley-output/shared-local/test_summary.csv)" > cayley-output/test_summary.csv
        for arm in shared-local shared-context; do
            awk -v arm="$arm" 'NR > 1 { print arm "," $0 }' "cayley-output/$arm/test_summary.csv"
        done >> cayley-output/test_summary.csv
        ;;
    *)
        printf 'usage: %s [dense|shared]\n' "$0" >&2
        exit 2
        ;;
esac
tar -czf cayley-results.tar.gz cayley-output
sha256sum cayley-results.tar.gz > cayley-results.tar.gz.sha256
