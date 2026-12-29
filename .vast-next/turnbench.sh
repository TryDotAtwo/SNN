set -euo pipefail
cd /root/react
trap 'echo $? > turnbench.exit' EXIT
test "$(cat rebuild.exit)" = 0
mkdir -p panel
tar xf ../moves.tgz -C panel
tar xf ../ev-control.tgz
tar xf ../treferences.tgz
tar xf turntrace.tgz out/turntrace
date -u
bash ../eval_cube_turns.sh .
tar czf turn-eval.tgz out/*/*_summary.csv out/*/*_work.csv out/*/*_script.csv out/*/*_probe*.csv out/mixed/*_test.csv out/turn*/*_test.csv out/trans/transformer_test.csv turnprobe.log turnscript.log turnbench.log
date -u
