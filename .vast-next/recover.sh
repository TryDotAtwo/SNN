set -euo pipefail
cd /root/react
trap 'echo $? > recover.exit' EXIT
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH
cp ../prepare_gesture.cpp ../run_paired_events.sh training/shd/
c++ -O3 -std=c++17 training/shd/prepare_gesture.cpp -o build/prepare_gesture
if [[ ! -s data/train.bin ]]; then
    build/prepare_gesture data train
fi
if [[ -d data/ibmGestureTrain && ! -L data/ibmGestureTrain && -s data/train.bin && -s data/train.users && -s data/train.gz ]]; then
    rm -rf -- /root/react/data/ibmGestureTrain
fi
tar xzf data/test.gz -C data
build/prepare_gesture data test
cp data/{test.tsv,train.tsv,train.users} out/
bash training/shd/run_paired_events.sh gesture reuse >out/train-and-bench.log 2>&1
tar czf gesture.tgz out recover.log
