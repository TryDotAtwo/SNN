set -euo pipefail
export PATH=/root/.cargo/bin:$PATH
url=https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale
if test "$1" = 2;then
 old=thin;new=full
 sed -i '/bash \/root\/cut14/d' training/shd/build_full.sh
 cp pristine/shd/full_backward.cu training/shd/full_backward.cu
else
 old=full;new=thin
 sed '/^bash go14/d' thin14 >modify14;bash modify14
fi
sed 's/speechfull/second14/g' buildspeech >buildsecond
bash buildsecond
cp out/full/weights.f32le $old.f32le
curl -fsSL --retry 5 "$url/mix14-$new.tgz"|tar xzO out/full/weights.f32le >$new.f32le
curl -fsSL --retry 5 "$url/cal12-shared.tgz"|tar xzO out/full/weights.f32le >shared.f32le
curl -fsSL --retry 5 "$url/head13.tgz"|tar xz deploy13.cpp shared-blend.w
g++ -O2 deploy13.cpp -o deploy13;./deploy13 shared blend
for k in full thin shared-blend;do
 bin=second14
 use=$k
 if test "$k" = shared-blend;then use=full;fi
 if test "$old" = "$use";then bin=speechfull;fi
 d=pair/$k
 SNN_REPORT_SPIKES=1 $bin/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint "$k.f32le" --benchmark-warmup 32 --out "$d" >"$k-eval.log" 2>&1
 echo "$k,$(tail -1 $d/benchmark.csv)"
 grep RESOURCE "$k-eval.log"|head -1 || true
 tail -1 "$d/activity.csv"
done
echo COMPLETE
