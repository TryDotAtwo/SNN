set -eu
export PATH=/root/.cargo/bin:$PATH
mkdir -p cmp12
g++ -O2 compare12.cpp -o compare12
./compare12 regional shared clip >thresholds.csv
for k in regional shared fixed rotate mean;do
 SNN_REPORT_SPIKES=1 speechfull/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out cmp12/$k >"$k".log 2>&1
 echo "$k,$(tail -1 cmp12/$k/benchmark.csv)"
done
sed -i '/encode10<<</r record10.cuh' training/shd/shd_full_cuda.cu
sed 's/speechfull/probebin/g' buildspeech >buildprobe
bash buildprobe
g++ -O2 stats12.cpp -o stats12
for k in regional shared fixed;do
 probebin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out diag/$k >probe.log 2>&1
 ./stats12 speech/test.bin >cmp12/$k/gate.csv
done
echo COMPLETE
