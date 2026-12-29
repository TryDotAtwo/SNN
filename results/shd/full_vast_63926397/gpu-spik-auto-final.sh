#!/usr/bin/env bash
set -euo pipefail
cd /root/snn-shd-full
while [[ ! -e results/spik-splitlr-pilots.finished ]]; do
    queue=$(ps -o stat= -p 11561)
    [[ -n "$queue" && "$queue" != Z* ]] || exit 1
    sleep 5
done
best=$(awk -F= '/^selected_epoch=/{split($3,a," "); split($4,l," "); print a[1],l[1],FILENAME}' \
    results/spik-splitlr-{base,narrow001,narrow003}.log | sort -k1,1gr -k2,2g | head -n1)
if [[ -z "$best" ]]; then
    printf 'No completed finite validation-only pilot\n' >&2
    exit 2
fi
read -r validation loss path <<<"$best"
case "$path" in
    *-base.log) rate=.0001; scale=1 ;;
    *-narrow001.log) rate=.001; scale=.1 ;;
    *-narrow003.log) rate=.003; scale=.033333333333 ;;
    *) exit 3 ;;
esac
batch=$(cat results/spik-splitlr-selected-batch.txt)
printf 'shape=shallow2\nbatch=%s\nloss_temperature=10\nfull_lr=%s\nwide_lr_scale=%s\nreadout_lr=.001\npilot_validation_accuracy=%s\npilot_validation_loss=%s\npilot_log=%s\n' \
    "$batch" "$rate" "$scale" "$validation" "$loss" "$path" | tee results/spik-final-selection.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash gpu-spik-final.sh ./build-spik-splitlr/spikcommander spik-final shallow2 "$batch" 10 "$rate" .001 stage "$scale"
