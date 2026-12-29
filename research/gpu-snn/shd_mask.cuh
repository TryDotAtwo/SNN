// Activity support measured on the training examples only. A suppressed
// cell stays present for alignment but cannot emit a spike anywhere.
__device__ unsigned* study_present;
extern "C" int study_mask(const unsigned char* activity){
    constexpr int N=shd::full::neurons;
    std::vector<unsigned> values(N/2);
    for(int j=0;j<N/2;j++){
        const int base=64*(j/32)+j%32;
        values[j]=(activity[base]?0xffffu:0u)|(activity[base+32]?0xffff0000u:0u);
    }
    unsigned* ptr=nullptr;
    auto size=values.size()*sizeof(unsigned);
    auto e=cudaMalloc(&ptr,size);
    if(!e)e=cudaMemcpy(ptr,values.data(),size,cudaMemcpyHostToDevice);
    if(!e)e=cudaMemcpyToSymbol(study_present,&ptr,sizeof(ptr));
    return int(e);
}
__device__ __forceinline__ unsigned kept(unsigned warp,unsigned index,unsigned lane){
    return study_present[warp*(shd::full::cells_per_warp/2)+index+lane];
}
