set -euo pipefail
cd /root
cp inner-src/{route21.cuh,back21.cuh} .
cp inner-src/ternary21.cuh local21.cuh
bash inner-src/boot21.sh
bash inner-src/patch21.sh 1
url=https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale
curl -fsSL --retry 6 "$url/results21.tgz"|tar xzO pair21.tgz|tar xzO outcover/weights.f32le >dense
curl -fsSL --retry 6 "$url/inner21-1.tgz"|tar xzO out21/weights.f32le >sparse
echo READY
