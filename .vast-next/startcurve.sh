set -euo pipefail
cd /root/react
trap 'echo $? > curves.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
for i in {1..110};do if test -e curvebuild.exit; then break;fi; sleep 2;done
test "$(cat curvebuild.exit)" = 0
date -u
bash training/beam/eval_cube_curves.sh .
mkdir -p curvefiles/out/{mixed,trans}
for arm in mixed trans;do
 cp out/$arm/*_curve_*.csv curvefiles/out/$arm/
 for name in out/$arm/*_curve_summary.csv;do
   cp "${name%_curve_summary.csv}"_probe*.csv curvefiles/out/$arm/
 done
done
cp curves/counts.bin curves/energy12.gate curvebuild.log curves.log curve-probe.log curvefiles/
tar czf curve-eval.tgz -C curvefiles .
date -u
