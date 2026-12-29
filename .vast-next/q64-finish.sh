set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
trap 'echo $? > report.exit' EXIT
cp cube_matched.cu build_cube_matched.sh training/beam/
CUBE_MATCH_CORE=1 bash training/beam/build_cube_matched.sh >matchcore-build.log 2>&1
mkdir -p matchcore coarse
cp fine/gpu.csv fine/cpu.txt matchcore/
./cube-build/cube_big pure-big-fit matchcore
./cube-build/cube_big pure-big-eval matchcore
cp old/pure/coarse*.csv coarse/
cp q.log io-eval.log fine/
cp pair.log coarse/
cp report.log matchcore/run.log
tar czf compare.tgz matched/matched*.csv fine/gpu_*.csv fine/counts_*.csv fine/profile.txt fine/q.log fine/io-eval.log coarse matchcore/*.txt matchcore/*.csv matchcore/run.log matchcore/final.bin
echo COMPLETE
