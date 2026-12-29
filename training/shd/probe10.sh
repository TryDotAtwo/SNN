set -eu
export PATH=/root/.cargo/bin:$PATH
if test "$1" = 1;then file=data/k4d60.bin;else file=speech/test.bin;fi
g++ -std=c++17 -O2 stat10.cpp -o stat10
until grep -q COMPLETE ab10.log;do sleep 12;done
sed '/encode10<<</r record10.cuh' model10.cu >training/shd/shd_full_cuda.cu
sed 's/extbench/probebin/g' buildext >buildprobe
bash buildprobe
probebin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$file" --benchmark-checkpoint out/full/weights.f32le --benchmark-warmup 32 --out diagnostic >probe-run.log 2>&1
./stat10 "$file" >gate.csv
cat gate.csv
echo COMPLETE
