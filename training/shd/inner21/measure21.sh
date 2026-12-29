set -eu
export PATH=/root/.cargo/bin:$PATH
url=https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale
mkdir -p pair21
cp out21/weights.f32le active21
cp active21 init21off
sed 's/"init21"/"init21off"/' reset21.cpp >silence21.cpp
g++ -O3 silence21.cpp -o silence21; ./silence21
run21(){
 SNN_REPORT_SPIKES=1 "$1"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$2" --benchmark-warmup 32 --out "pair21/$3" >"$3-pair.log" 2>&1
 echo "$3";grep -m1 RESOURCE "$3-pair.log";tail -1 "pair21/$3/benchmark.csv";tail -1 "pair21/$3/activity.csv"
}
run21 speechfull ctrl21.f32le base
run21 inner21 active21 inline
run21 packed21 active21 packed
run21 packed21 init21off localoff
echo FIRST
curl -fsSL --retry 4 "$url/inner21-0.tgz" -o float21.tgz
tar xzfO float21.tgz out21/weights.f32le >float21.f32le
run21 fp21 float21.f32le float
echo DONE
