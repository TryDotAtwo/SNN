#!/usr/bin/env bash
set -euo pipefail
id=${CONTAINER_ID:-}
key=${CONTAINER_API_KEY:-}
[[ "$id" =~ ^[0-9]+$ && -n "$key" ]]
stop_epoch=$(date -u -d '2026-12-04 13:20:00Z' +%s)
umask 077
{
    printf 'instance=%s deadline_epoch=%s\n' "$id" "$stop_epoch"
    while [[ $(date +%s) -lt "$stop_epoch" ]]; do sleep 15; done
    for attempt in $(seq 1 30); do
        if printf 'Authorization: Bearer %s\n' "$key" | curl -fsS --max-time 10 -H @- \
            -H 'Content-Type: application/json' -X PUT --data '{"state":"stopped"}' \
            "https://console.vast.ai/api/v0/instances/$id/" >/dev/null; then exit 0; fi
        sleep 5
    done
    exit 1
} </dev/null >/root/.snn-leak-seed3-stop.log 2>&1 &
