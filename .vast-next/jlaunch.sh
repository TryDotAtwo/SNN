#!/usr/bin/env bash
set -euo pipefail
cd /root/react
trap 'echo $? > compare.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
until test -e joint.exit;do sleep 3;done
test "$(cat joint.exit)" = 0
tar xf joint-fit.tgz -C . out/joint
date -u
bash eval_cube_joint.sh .
date -u
tar czf comparison.tgz out/host.txt out/trans/epochs.csv out/transformer.log out/*/*_summary.csv out/*/*_test.csv out/*/*_work.csv compare.log
tar czf transfinal.tgz out/trans/final.bin
