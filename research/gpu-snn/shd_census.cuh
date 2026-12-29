// Each lane owns both bits of one pair for every tick. Across launches
// the current stream is serial. Bit 0 (16) records any spike and bit 1
// (17) any silence at this exact neuron and tick across the official split.
__device__ unsigned* study_tape;
__device__ __forceinline__ void study_seen(unsigned tick,unsigned warp,unsigned off,unsigned lane,unsigned fired){
    constexpr unsigned words=shd::full::cells_per_warp/2;
    const unsigned q=fired&0x10001u;
    study_tape[(tick*shd::full::warps+warp)*words+off+lane] |= q | ((q^0x10001u)<<1);
}
static unsigned* study_storage;
extern "C" int study_begin(){
    const size_t bytes=size_t(100)*shd::full::neurons/2*sizeof(unsigned);
    auto e=cudaMalloc(&study_storage,bytes);
    if(!e)e=cudaMemset(study_storage,0,bytes);
    if(!e)e=cudaMemcpyToSymbol(study_tape,&study_storage,sizeof(study_storage));
    return int(e);
}
extern "C" int study_end(unsigned char *mask){
    constexpr int N=shd::full::neurons;
    constexpr int C=shd::full::cells_per_warp;
    std::vector<unsigned> values(size_t(100)*N/2);
    auto e=cudaMemcpy(values.data(),study_storage,values.size()*sizeof(unsigned),cudaMemcpyDeviceToHost);
    cudaFree(study_storage);
    if(e)return int(e);
    for(int t=0;t<100;t++)for(int w=0;w<shd::full::warps;w++)
        for(int i=0;i<C/2;i++){
            unsigned v=values[(t*shd::full::warps+w)*(C/2)+i];
            for(int h=0;h<2;h++){
                const int k=w*C+(i/32)*64+h*32+i%32;
                const unsigned q=(v>>(16*h))&3u;
                if(!q)return -1;
                if(q==3)mask[k]=2;
                else if(q==1&&!mask[k])mask[k]=1;
            }
        }
    return 0;
}
