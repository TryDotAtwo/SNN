set -eu
cd /root
cat >>cut14 <<'EOF'
for f in "$1"/region_{training,inference}_device.cuh;do
 sed -i '/const float\* slab = weights +/r /root/local21.cuh
 /const unsigned packed_current =/r /root/route21.cuh
 /const unsigned packed_current =/,/if constexpr (RegionalDynamics) {/ { /if constexpr (RegionalDynamics) {/!d; }
 /__half2 sum = __hadd2(extra_bias\[g\], current\[region\]);/a\            sum = __hadd2(sum,add21(2,pack_cuda_spikes?((previous_extra>>g)\&0x00010001u):pack_half2(extra_spikes[g])));
 s/const __half2 input = __hadd2(unpack_half2(drive.b\[p\]), current\[region\]);/const __half2 input = __hadd2(__hadd2(unpack_half2(drive.b[p]), current[region]),add21(tile\/6,spikes[tile].b[p]));/
 ' "$f"
 test "$(grep -c 'add21(' "$f")" = 2
 grep -q c21 "$f"
done
EOF
cd training/shd
sed -i '
 /constexpr int time_tile =/r /root/back21.cuh
 /const int fragment = cell \/ pair_cells;/i\        tensor_error += credit21(later,weights,tensor_cell);
 /cuda_membrane = __half2float(later\[cuda_cell\]);/a\            cuda_error += credit21(later,weights,cuda_cell);
 /gradient_tensor<true><<<tile_count, weights_per_tile, 0, stream>>>/,+1c\                grad21<<<warps*3,256,0,stream>>>(voltage,out,grad,ticks,inv_scale,thresholds);
' full_backward.cu
grep -n 'credit21(\|grad21<' full_backward.cu
sed -i '
 /const int degree = row.end - row.begin;/,/const TransportEdge edge = edges\[row.begin + j\];/c\    for(int id=row.begin;id<row.end;id++){const TransportEdge edge=edges[id];const unsigned q21=master[id]>=0.5f?1u:master[id]<=-0.5f?2u:0u;const int shift21=edge.shift==20?19:edge.shift;
 /if (edge.shift == 20) continue;/d
 s/field_mask(edge.shift) << edge.shift/3u << shift21/
 s/unsigned(q\[j\]) << edge.shift/q21 << shift21/
 s/const unsigned q = (plan\[e.word\] >> e.shift) \& field_mask(e.shift);/const unsigned q=(plan[e.word]>>(e.shift==20?19:e.shift))\&3u;/
 s/const float weight = e.shift == 20 .*;/const float weight=float(int(q\&1u)-int(q>>1));/
 s/if (edge_grad \&\& e.shift != 20)/if (edge_grad)/
' full_transport.cu
sed -i '
 s/if (updated != 0) throw std::runtime_error("inactive local slots changed");/if (updated == 0) throw std::runtime_error("no active local updates");/
 s/else next = fminf(8.f, fmaxf(0.25f, next));/else next = fminf(8.f, fmaxf(-8.f, next));/
 s/weight_count_, 0.25f, 8.f, "route coefficient"/weight_count_, -8.f, 8.f, "route coefficient"/
 /^    float value = master\[index\];/a\    if(local<3072){effective[index]=TERN21? (float(value>=1.f/512)-float(value<=-1.f/512))*(1.f/256):__half2float(__float2half_rn(value));return;}
' shd_full_cuda.cu
sed -i "1i#define TERN21 $1" shd_full_cuda.cu
grep -n 'TERN21' shd_full_cuda.cu
cd /root
cp src15/out/full/weights.f32le init21
cat >reset21.cpp <<'EOF'
#include <cstdio>
int main(){FILE*f=fopen("init21","r+b");if(!f)return 1;float z[3072]={};for(int w=0;w<552;w++){if(fseek(f,4L*w*6144,SEEK_SET)||fwrite(z,4,3072,f)!=3072)return 1;}return fclose(f);}
EOF
g++ reset21.cpp -o reset21;./reset21
sed 's/speechfull/inner21/g' buildspeech >build21
bash build21
