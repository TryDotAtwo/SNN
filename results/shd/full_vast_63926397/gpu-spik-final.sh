#!/usr/bin/env bash
set -uo pipefail
cd /root/snn-shd-full
if (($# < 8 || $# > 9)); then
    echo 'usage: gpu-spik-final.sh BINARY TAG SHAPE BATCH FULL_TEMP FULL_LR HEAD_LR {global|stage} [WIDE_LR_SCALE]' >&2
    exit 2
fi
bin=$1
tag=$2
shape=$3
batch=$4
temp=$5
full_lr=$6
head_lr=$7
clip=$8
width_scale=${9:-1}
epochs=12
accumulation=$((16 / batch))
if ((batch * accumulation != 16)); then
    echo 'physical batch must divide 16' >&2
    exit 2
fi
clip_args=(--clip-grad 1)
if [[ "$clip" == stage ]]; then
    clip_args+=(--clip-grad-per-stage)
fi
common=(--shape "$shape" --precision bf16 --seed 1)
data_args=(--train data/train.bin --test data/test.bin)
status=0
for mode in random readout full; do
    dest="results/$tag-$mode-s1"
    args=(--epochs "$epochs" --batch "$batch" --accumulation "$accumulation" --loss-temperature "$temp" --progress 64)
    case "$mode" in
        random) args=(--epochs 0 --batch "$batch" --loss-temperature "$temp") ;;
        readout) args+=(--lr "$head_lr") ;;
        full) args+=(--lr "$full_lr" --lr-scr-wide-scale "$width_scale" "${clip_args[@]}") ;;
    esac
    if "$bin" --mode "$mode" "${common[@]}" "${data_args[@]}" "${args[@]}" --out "$dest" >"$dest.log" 2>&1; then
        touch "$dest.ready"
        printf '%s training and official test complete\n' "$mode"
        graph="results/infer-$tag-$mode"
        if "$bin" --mode benchmark "${common[@]}" --loss-temperature "$temp" \
            --checkpoint "$dest/best.pt" --test data/test.bin --out "$graph" --batch 1 \
            --benchmark-warmup 32 --benchmark-samples 512 --progress 128 --cuda-graph >"$graph.log" 2>&1; then
            touch "$graph.ready"
            printf '%s CUDA Graph timing complete\n' "$mode"
        else
            printf '%s CUDA Graph timing failed, retain first log and run eager\n' "$mode"
            eager="$graph-eager"
            if "$bin" --mode benchmark "${common[@]}" --loss-temperature "$temp" \
                --checkpoint "$dest/best.pt" --test data/test.bin --out "$eager" --batch 1 \
                --benchmark-warmup 32 --benchmark-samples 512 --progress 128 >"$eager.log" 2>&1; then
                touch "$eager.ready"
            else
                status=1
            fi
        fi
    else
        printf '%s failed, see %s.log\n' "$mode" "$dest"
        status=1
    fi
done
printf '%s\n' "$status" >"results/$tag.exit-code"
exit "$status"
