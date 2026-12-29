set -euo pipefail
cd /root/react
trap 'echo $? > spbench.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
until test -e sfit.exit;do sleep 3;done
test "$(cat sfit.exit)" = 0
mkdir -p panel out/mixed
tar xf ../moves.tgz -C panel
tar xf ../treferences.tgz
cp segments25/mixed/out/mixed/final.{io,f32le} out/mixed/
date -u
bash training/beam/eval_cube_spikes.sh .
tar czf spike-eval.tgz out/mixed/*_summary.csv out/mixed/*_work.csv out/mixed/*_script.csv out/mixed/*_probe*.csv out/mixed/*_test.csv sp-probe.log sp-script.log spbench.log
date -u
