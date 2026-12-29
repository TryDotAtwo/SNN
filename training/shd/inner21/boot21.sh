set -eu
export PATH=/root/.cargo/bin:$PATH
curl -fsSL --retry 6 https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/loop15-zero.tgz -o src15.tgz
mkdir -p src15;tar xzf src15.tgz -C src15
cp src15/{job14,job15,cut14,thin14,patch14,no15,core10.cuh,mix14.cuh} .
bash job15 2 >job15.log 2>&1
sed '/^bash go14/d' no15 >preparezero
bash preparezero
echo ready
sed '/^ bash training\/shd\/build_full.sh .* >>/d' buildspeech >prepare21
bash prepare21
echo genready
