set -euo pipefail
cd /root/react
trap 'echo $? > large.exit' EXIT
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
export SHD_CUBE_PATH=1 SHD_CUBE_PACKED_CARRY=1 SHD_CUBE_FAST_INFER=1 CUBE_EVENT_TICKS=25 CUBE_PATH_MODE=integral
export CUBE_COPIES=2 CUBE_QUEUE=1 CUBE_EARLY=0 CUBE_UNROLL=1
rustc --edition 2021 -O training/beam/cube_response_curve.rs -o fitcurve
rustc --edition 2021 -O training/beam/cube_gate_energy.rs -o energy
mkdir -p big/{curves,out/mixed,out/trans}
cp out/mixed/final.{io,f32le} big/out/mixed/
cp out/trans/final.bin big/out/trans/
ln -s ../panel big/panel
./energy out/mixed/final.io big/curves
CUBE_LINEAR_TABLE=big/curves/linear.bin ./fitcurve curves/cal.bin big/curves/counts.bin
date -u
bash training/beam/build_cube_batch.sh front link >bigbuild.log 2>&1
date -u
bash training/beam/eval_cube_large.sh big
cd big
tar czf ../large-eval.tgz curves out/*/*_test.csv out/*/*_summary.csv out/*/*_work.csv out/*/*_probe.csv out/*/*_probe.time.csv curve-probe.log
date -u
