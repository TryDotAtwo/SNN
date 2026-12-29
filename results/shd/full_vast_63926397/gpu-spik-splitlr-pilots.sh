#!/usr/bin/env bash
set -uo pipefail
cd /root/snn-shd-full
batch=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ./build-spik-short/spikcommander --smoke-train --shape shallow2 --precision bf16 --train data/train.bin \
    --batch 8 --lr 0.0001 --smoke-steps 7 --smoke-warmup 2 --clip-grad 1 --clip-grad-per-stage \
    >results/spik-shallow2-b8-expandable.log 2>&1; then
    speed=$(sed -n 's/.*warmed_clips_per_second=//p' results/spik-shallow2-b8-expandable.log)
    if awk -v rate="$speed" 'BEGIN{exit !(rate>9.248666068)}'; then batch=8; fi
fi
printf '%s\n' "$batch" >results/spik-splitlr-selected-batch.txt
while [[ ! -e spik-splitlr.ready ]]; do
    queue=$(ps -o stat= -p 11282)
    [[ -n "$queue" && "$queue" != Z* ]] || exit 2
    sleep 2
done
bin=./build-spik-splitlr/spikcommander
"$bin" --self-test --device cuda:0 >results/spik-splitlr-self.log 2>&1 || exit 3
for item in 'base .0001 1' 'narrow001 .001 .1' 'narrow003 .003 .033333333333'; do
    read -r name lr width_scale <<<"$item"
    tag="spik-splitlr-$name"
    "$bin" --mode full --shape shallow2 --precision bf16 --train data/train.bin --out "results/$tag" \
        --epochs 1 --seed 1 --batch "$batch" --accumulation "$((16/batch))" --lr "$lr" \
        --lr-scr-wide-scale "$width_scale" --clip-grad 1 --clip-grad-per-stage --loss-temperature 10 \
        --validation-only --train-limit 1536 --validation-limit 512 --progress 32 >"results/$tag.log" 2>&1
    printf '%s status=%s\n' "$tag" "$?"
done
touch results/spik-splitlr-pilots.finished
