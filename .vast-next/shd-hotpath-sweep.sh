#!/usr/bin/env bash
set -euo pipefail
cd /root/shd-hotpath
driver=$PWD/driver.sh

[[ -f base.ready ]]
tr -d '\r' <inputs/overlay.sha256 | sha256sum -c - >results/overlay.log
tar -xzf inputs/overlay.tar.gz -C source

export SHD_INFERENCE_LINK_BASE=$PWD/variants/link-support
bash source/training/shd/build_full.sh "$SHD_INFERENCE_LINK_BASE" support >results/link-support.log 2>&1

build() {
    local name=$1
    shift
    env "$@" bash "$driver" compile "$name"
}

specs=(
    'same128'
    'joint-const SHD_INFERENCE_JOINT_PARAMETERS=1'
    'register-stripe SHD_INFERENCE_JOINT_PARAMETERS=2'
    'register-all SHD_INFERENCE_JOINT_PARAMETERS=3'
    'input-guard SHD_INFERENCE_EXTERNAL=guard'
    'input-prefetch SHD_INFERENCE_EXTERNAL=prefetch'
    'tile-popc SHD_INFERENCE_COUNT=tile-popc-mod'
    'no-count SHD_INFERENCE_COUNT=no-count-mod'
    'hard-reset SHD_INFERENCE_HARD_RESET_ABLATION=1'
    'overlap SHD_INFERENCE_SCHEDULE=compact-overlap'
)
names=()
for ((first = 0; first < ${#specs[@]}; first += 3)); do
    jobs=()
    batch_names=()
    for spec in "${specs[@]:first:3}"; do
        read -r -a words <<<"$spec"
        names+=("${words[0]}")
        batch_names+=("${words[0]}")
        build "${words[@]}" & jobs+=("$!")
    done
    for i in "${!jobs[@]}"; do
        if ! wait "${jobs[i]}"; then
            printf '%s build failed\n' "${batch_names[i]}" >&2
        fi
    done
done
for name in "${names[@]}"; do
    if [[ -x variants/$name/shd_train_full ]]; then
        nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,pstate --format=csv -f "results/telemetry-$name.csv"
        if ! bash "$driver" bench "$name"; then printf '%s run failed\n' "$name" >&2; fi
    fi
done
touch sweep.ready
