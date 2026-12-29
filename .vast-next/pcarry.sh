#!/usr/bin/env bash
set -euo pipefail
cd /root/react
trap 'echo $? > carry.exit' EXIT
until test -e speed.exit;do sleep 2;done
test "$(cat speed.exit)" = 0
bash training/beam/eval_cube_fast25.sh . carry
tar czf carry.tgz out/joint/{base_reset,fp16_reset,base_dense,fp16_dense}*_{summary,test,work}.csv carry.log
date -u
