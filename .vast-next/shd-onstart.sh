#!/usr/bin/env bash
set -eu
id=${CONTAINER_ID:-}
key=${CONTAINER_API_KEY:-}
[ "$id" ] && [ "$key" ] && command -v curl >/dev/null
umask 077
{
  printf '%s\n' 1796376878 > /root/.snn-gpu-stop-deadline
  while [ "$(date +%s)" -lt 1796376878 ]; do sleep 20; done
  for attempt in $(seq 1 30); do
    if printf 'Authorization: Bearer %s\n' "$key" | curl -fsS --max-time 12 -H @- -H 'Content-Type: application/json' -X PUT --data '{"state":"stopped"}' "https://console.vast.ai/api/v0/instances/$id/" >/dev/null; then break; fi
    sleep 5
  done
} </dev/null >/root/.snn-gpu-stop.log 2>&1 &
