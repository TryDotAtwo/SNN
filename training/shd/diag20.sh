set -eu
export PATH=/root/.cargo/bin:$PATH SNN_OUTPUT_CLASSES=20 SHD_CUDA_ARCH=sm_86 SHD_INFERENCE_SCHEDULE=packed SNN_VALID_IDS=/root/held NVCC_PREPEND_FLAGS=-DSHD_STREAM_FINE
k=speechfull
cat >gatecheck20.cuh <<'CHECK'
if (prediction && !packed20_ && ARM20==3) {
    masks20_.resize(700);
    pack20<<<grid(700),threads>>>(readout,masks20_.get());
    std::vector<uint2> hm(700);
    CUDA_CHECK(cudaMemcpy(hm.data(),masks20_.get(),5600,cudaMemcpyDeviceToHost));
    int pos=0,neg=0;
    for(auto m:hm){pos+=__builtin_popcount(m.x);neg+=__builtin_popcount(m.y);}
    fprintf(stderr,"EDGES %d %d %d offset=%d\n",pos,neg,19600-pos-neg,int(shape::parameters+G8));
}
static int checks20=0;
if (prediction && ARM20==3 && checks20<32) {
    std::vector<float> ax(7000),ay(7000);
    gate8<<<50,160>>>(u8_.get(),readout,a8_.get(),0);
    CUDA_CHECK(cudaMemcpy(ax.data(),a8_.get(),28000,cudaMemcpyDeviceToHost));
    pop20<<<50,160>>>(u8_.get(),masks20_.get(),a8_.get());
    CUDA_CHECK(cudaMemcpy(ay.data(),a8_.get(),28000,cudaMemcpyDeviceToHost));
    for(int j=0;j<7000;++j)if(ax[j]!=ay[j])throw std::runtime_error("packed mismatch");
    if(++checks20==32){
        fprintf(stderr,"MATCH 224000\n");
        for(int q=0;q<2;++q){
            Event start20,end20;
            CUDA_CHECK(cudaEventRecord(start20.get()));
            for(int rep=0;rep<500;++rep){
                if(q)pop20<<<50,160>>>(u8_.get(),masks20_.get(),a8_.get());
                else gate8<<<50,160>>>(u8_.get(),readout,a8_.get(),0);
            }
            CUDA_CHECK(cudaEventRecord(end20.get()));
            CUDA_CHECK(cudaEventSynchronize(end20.get()));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,start20.get(),end20.get()));
            fprintf(stderr,"GATE_US %d %.4f\n",q,ms*2.f);
        }
    }
}
CHECK
cp gatecheck20.cuh training/shd/
cp template20 training/shd/write8.cuh
sed 's/;if(training)packed20_=false;/;\n#include "gatecheck20.cuh"\nif(training)packed20_=false;/' model20.cu >training/shd/shd_full_cuda.cu
bash training/shd/relink20.sh $k shd_full_cuda >diagcompile.log 2>&1
nvcc -arch=sm_86 -shared $k/{shd_full_cuda,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o $k/libshd_cuda.so
$k/shd_train_full --model full-adaptive --hidden 1059840 --seed 1 --test speech/test.bin --benchmark-checkpoint arm3/w --benchmark-warmup 32 --out diag20 >diag.log 2>&1
grep -E 'EDGES|MATCH|GATE_US' diag.log
cp model20.cu training/shd/shd_full_cuda.cu
echo DONE
