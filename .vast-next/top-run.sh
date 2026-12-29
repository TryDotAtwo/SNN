set -euo pipefail
cd /root/react
trap 'echo $? > top-run.exit' EXIT
tar xf project.tgz
sed '/^run external /,$d' training/beam/eval_cube_spikes.sh > eval-top.sh
echo "run top out/task/top.bin 1 1" >> eval-top.sh
bash eval-top.sh .
tar czf top-eval.tgz out/mixed/top_summary.csv out/mixed/top_work.csv out/mixed/top_script.csv out/mixed/top_probe*.csv out/mixed/top_test.csv top-run.log
