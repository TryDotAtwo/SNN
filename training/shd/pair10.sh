set -eu
export PATH=/root/.cargo/bin:$PATH
if test "$1" = 1;then
  mkdir -p mem8
  curl -fsSL --retry 5 https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/main/timescale/write8-memory.tgz | tar xz -C mem8 --wildcards '*weights.f32le'
  dir=mem8/out; ctrl=ctrl; testset=data/k4d60.bin; build=build8; bin=fine
else
  dir=orig/out;ctrl=raw;testset=speech/test.bin;build=buildspeech;bin=speechfull
fi
until grep -q COMPLETE job10.log;do sleep 15;done
cp training/shd/shd_full_cuda.cu model10.cu
sed -i 's/encode10<<<grid(7000),threads>>>(features_.get(),/encode8<<<grid(7000),threads>>>(set.frames.get(),row,/' training/shd/shd_full_cuda.cu
sed "s/$bin/extbench/g" "$build" >buildext
bash buildext
for variant in internal external direct;do
 unset RAW8
 case $variant in
 internal) w=out/full;exe=$bin;;
 external) w=$dir/full;exe=extbench;;
 direct) w=$dir/$ctrl;exe=extbench;export RAW8=1;;
 esac
 SNN_REPORT_SPIKES=1 "$exe"/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test "$testset" --benchmark-checkpoint "$w"/weights.f32le --benchmark-warmup 32 --out paired/$variant >"$variant".log 2>&1
 echo "$variant,$(tail -1 paired/$variant/benchmark.csv)"
done
echo COMPLETE
