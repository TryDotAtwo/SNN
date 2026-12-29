set -euo pipefail
cd /root/react
trap 'echo $? > speed.exit' EXIT
test "$(cat setup.exit)" = 0
bash training/beam/eval_cube_fast25.sh .
tar czf speed.tgz logs out/host.txt out/joint/*_summary.csv out/joint/*_test.csv out/joint/*_work.csv speed.log
