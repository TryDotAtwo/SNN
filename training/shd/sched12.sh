set -euo pipefail
curl -fsSL --retry 5 https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/cal12-shared.tgz | tar xzO out/full/weights.f32le >shared.f32le
test "$(stat -c %s shared.f32le)" = "$(stat -c %s clip.f32le)"
until grep -q COMPLETE job12.log;do sleep 12;done
cp out/full/weights.f32le regional.f32le
bash panel12
