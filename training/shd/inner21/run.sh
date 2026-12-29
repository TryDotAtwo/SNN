set -eu
# Fresh CUDA 12.8 devel host, copied to /root/inner-src.
src="$(cd "$(dirname "$0")" && pwd)"
cd /root
cp "$src/run.sh" job21
case "${1:-}" in
 0) family=float;;
 1) family=ternary;;
 *) echo 'Choose 0 for FP16 or 1 for ternary' >&2; exit 2;;
esac
cp "$src"/{route21.cuh,back21.cuh,stats21.cpp} .
cp "$src"/"$family"21.cuh local21.cuh
for name in boot21 patch21 train21 pack21;do cp "$src/$name.sh" "$name";done
bash boot21 >boot21.log 2>&1
if test "$1" = 1;then bash buildspeech;fi
if test "$1" = 0;then sed -i 's/HYBRID_REGION_TICK_UNROLL=5/HYBRID_REGION_TICK_UNROLL=1/' training/shd/build_full.sh;fi
bash patch21 "$1" >job21.log 2>&1
bash train21 >>job21.log 2>&1
bash pack21 "$1" >pack21.log 2>&1
