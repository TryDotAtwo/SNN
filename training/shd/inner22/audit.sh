set -eu
cd /root
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
mkdir -p audit
cp -a fast22 audit22
cp inner21/shd_train_full audit22/
cat >audit.cuh <<'END'
__device__ unsigned used22[1059840];
extern "C" void dump22(int reset){
 if(reset){cudaMemsetToSymbol(used22,0,sizeof(used22));return;}
 static unsigned a[1059840];
 if(cudaMemcpyFromSymbol(a,used22,sizeof(a))!=cudaSuccess)abort();
 FILE*f=fopen("used.bin","wb");fwrite(a,sizeof(a),1,f);fclose(f);
}
END
sed -i 's/cudaMemsetToSymbol(used22,0,sizeof(used22))/static unsigned zero[1059840];cudaMemcpyToSymbol(used22,zero,sizeof(used22))/' audit.cuh
cat audit.cuh fast22/region_inference_device.cuh >audit22/region_inference_device.cuh
sed -i 's/unsigned f21, unsigned pair21/unsigned t22,unsigned f21, unsigned pair21/
s/add21(2,pack/add21(24+g,2,pack/
s/add21(tile\/6/add21(tile*2+p,tile\/6/
 /unsigned h21=__ballot_sync/a\        unsigned idx22=(warp*60+2*t22)*32+lane; if(pair21\&65535u)used22[idx22]++; if(pair21>>16)used22[idx22+32]++;
' audit22/region_inference_device.cuh
sed '1i extern "C" void dump22(int);
 /if (census) spike_total.zero();/a\        if(census)dump22(1);
 /if (census) event_panel::report/i\        if(census)dump22(0);
' training/shd/shd22.cu >training/shd/audit22.cu
sed 's/shd22/audit22/g' training/shd/build22.sh >training/shd/audit22.sh
bash training/shd/audit22.sh audit22 >audit22.log 2>&1
g++ -O3 inner22/usage.cpp -o usage
for k in 1 2 4 6 8 12 16 20 24 28 32 -1;do
 ./mask dense $k masked >/dev/null
 SNN_REPORT_SPIKES=1 audit22/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint masked --benchmark-warmup 32 --out audit/$k >audit/$k.log 2>&1
 ./usage $k
done
echo DONE
