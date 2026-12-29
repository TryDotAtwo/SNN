set -euo pipefail
export PATH=/root/.cargo/bin:$PATH
url=https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale
# The paired host already ran thin14. Change only the tensor part for the second build.
sed '/^bash modify15$/d;/^bash go14$/d' no15 >change15
bash change15
sed 's/speechfull/zero15/g' buildspeech >buildzero
bash buildzero
cp out/full/weights.f32le thin16.f32le
curl -fsSL --retry 5 "$url/loop15-zero.tgz"|tar xzO out/full/weights.f32le >zero16.f32le
curl -fsSL --retry 5 "$url/mix14-thin.tgz"|tar xzO out/full/weights.f32le >thin8.f32le
for k in thin8 thin16 zero16;do
 bin=speechfull
 if test $k = zero16;then bin=zero15;fi
 d=pair/$k
 SNN_REPORT_SPIKES=1 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out "$d" >"$k-eval.log" 2>&1
 echo "$k,$(tail -1 $d/benchmark.csv)"
 grep RESOURCE "$k-eval.log"|head -1 || true
 tail -1 "$d/activity.csv"
done
for k in thin16 zero16;do
 bin=speechfull
 if test $k = zero16;then bin=zero15;fi
 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --train speech/train.bin --batch 16 --lr .0001 --epochs 1 --pilot-samples 512 --out pilot/$k >pilot-$k.log 2>&1
 grep '^train,' pilot-$k.log
done
echo COMPLETE
