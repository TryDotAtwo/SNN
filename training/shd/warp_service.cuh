// Included by the inference generator inside region_snn_inference.
static_assert(block_warps==12 && !count_mailboxes && SHD_ROUTE_SCALE==64);
constexpr unsigned svc_base=(relay_mailbox_words+1u)&~1u;
constexpr unsigned svc_slots=svc_base+2*block_warps;
constexpr unsigned io_output=svc_slots+8*max_regions_per_block;
constexpr unsigned svc_words=svc_io?io_output+24*max_regions_per_block:svc_slots;
#ifdef SHD_SERVICE_STATS
__device__ uint2 arrivals[warps];
#endif

// A single aligned 64-bit publication covers all destination regions of one warp.
__device__ __forceinline__ unsigned long long read_sum(const unsigned* m,unsigned w){
    unsigned long long v;
    unsigned a=__cvta_generic_to_shared(m+svc_base+2*w);
    asm volatile("ld.relaxed.cta.shared.u64 %0,[%1];":"=l"(v):"r"(a):"memory");
    return v;
}
__device__ __forceinline__ void aggregate(unsigned role,const unsigned* plans,unsigned* m,unsigned* done,unsigned ticks){
    constexpr int n=block_warps/svc_sum;
    unsigned addr[n][2],coeff[n][2],third[n][2];
    unsigned lane=threadIdx.x%32;
    #pragma unroll
    for(int j=0;j<n;j++){
        const unsigned* rec=plans+(blockIdx.x*block_warps+role+j*svc_sum)*plan_stride;
        #pragma unroll
        for(int r=0;r<2;r++){
            unsigned route=rec[4+32*r+lane];
            addr[j][r]=mirror_address(route,m);
            coeff[j][r]=(route&1023u)|(((route>>10)&1023u)<<16);
            third[j][r]=(route>>20)&1u;
        }
    }
    for(unsigned t=0;t<ticks;t+=32){
        unsigned seq=0;
        while(!relay_detail::finished(done,lane)){
            ++seq;
            #pragma unroll
            for(int j=0;j<n;j++){
                unsigned a=__popc(read_mirror(addr[j][0])),b=__popc(read_mirror(addr[j][1]));
                unsigned xy=__reduce_add_sync(0xffffffffu,a*coeff[j][0]+b*coeff[j][1]);
                unsigned z=__reduce_add_sync(0xffffffffu,a*third[j][0]+b*third[j][1]);
                unsigned long long v=xy|(static_cast<unsigned long long>(z)<<32);
#ifdef SHD_SERVICE_STATS
                v|=static_cast<unsigned long long>(seq)<<48;
#endif
                if(!lane){
                    unsigned dst=__cvta_generic_to_shared(m+svc_base+2*(role+j*svc_sum));
                    asm volatile("st.relaxed.cta.shared.u64 [%0],%1;"::"r"(dst),"l"(v):"memory");
                }
            }
        }
        if(t+32<ticks)episode_boundary(m,svc_slots);
        else if constexpr(svc_io)asm volatile("barrier.sync 2;":::"memory");
    }
}
// I/O warp stages the next input and drains the previous output at the
// existing episode boundary. No per-tick rendezvous or lossy output.
__device__ __forceinline__ void service_io(const half* x,unsigned* y,unsigned* m,
                                            unsigned first,unsigned count,unsigned ticks){
    unsigned l=threadIdx.x%32;
    for(unsigned t=0;t<ticks;t+=32){
        unsigned next[8]={};
        if(t+32<ticks && l<count){
            #pragma unroll
            for(int k=0;k<8;k++)next[k]=__half_as_ushort(x[(t+32+k)*region_graph::roi_count+first+l]);
        }
        if(t+32<ticks)asm volatile("barrier.sync 1;":::"memory");
        else asm volatile("barrier.sync 2;":::"memory");
        if(l<count){
            #pragma unroll
            for(int k=0;k<24;k++)y[((t/32)*24+k)*region_graph::roi_count+first+l]=m[io_output+k*max_regions_per_block+l];
            if(t+32<ticks){
                #pragma unroll
                for(int k=0;k<8;k++)m[svc_slots+k*max_regions_per_block+l]=next[k];
            }
        }
        if(t+32<ticks){
            for(unsigned j=threadIdx.x;j<svc_slots;j+=blockDim.x)m[j]=0;
            asm volatile("barrier.sync 1;":::"memory");
        }
    }
}
