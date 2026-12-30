// SPDX-License-Identifier: Apache-2.0
// Included *inside* namespace ensemble by build2.py. Both controller and
// decoder consume exactly the same compressed output. No teacher at inference.
struct Neurons {
    float v=0, last=0, trace=0;
    float local_v=0, local_last=0, local_trace=0;
};
static_assert(sizeof(Neurons)==6*sizeof(float));

// Each lane represents one district of complete experts. The leaf messages
// stay scalar. No on/off gates, specialist input filters or activation masks.
// syn rows 0:33 feed-forward, 33:65 recurrent, 65 header, 66:70 district.
// Remaining [33,G] coefficients predict a signed correction for each expert.
__device__ inline unsigned upper(const Job& j, int r, int s, Neurons& h){
    const int lane=threadIdx.x&31;
    const size_t index=size_t(r)*j.slots+s;
    const float* x=j.message+index*j.w;
    const float* syn=j.syn;
    int kind=int(syn[65*32]), width=int(syn[65*32+1]);
    const int g=j.w/width;
    float pooled=0;
    for(int i=lane;i<g;i+=32)
        for(int d=0;d<width;++d) pooled+=x[i*width+d];
    float z=pooled;
    if(kind>=2){
        const float keep=syn[69*32+lane];
        const float drive=fmaf(pooled,syn[66*32+lane],
                               fmaf(h.local_last,syn[68*32+lane],syn[67*32+lane]));
        h.local_v=fmaf(h.local_v,keep,drive);
        h.local_last=float(h.local_v>=1.f);
        if(h.local_last) h.local_v=0;
        h.local_trace=fmaf(keep,h.local_trace,h.local_last);
        z=h.local_trace;
        if(kind==3){
            if(j.hidden) j.hidden[index*32+lane]=z;
            return 0;
        }
    }
    float a=syn[1024+lane];
    const float previous=h.trace;
    if(kind==0){
        #pragma unroll
        for(int d=0;d<32;++d)
            a=fmaf(__shfl_sync(full,z,d),syn[32*d+lane],a);
        a+=(1-j.leak)*__shfl_sync(full,h.last,(lane+31)&31);
    }else{
        #pragma unroll 4
        for(int d=0;d<32;++d){
            a=fmaf(__shfl_sync(full,z,d),syn[32*d+lane],a);
            a=fmaf(__shfl_sync(full,previous,d),syn[32*(33+d)+lane],a);
        }
    }
    h.v=fmaf(j.leak,h.v,a);
    h.last=float(h.v>=1.f);
    if(h.last) h.v=0;
    h.trace=fmaf(j.leak,h.trace,h.last);
    if(j.hidden) j.hidden[index*32+lane]=h.trace;
    if(j.commands && j.loop && ((s+1)*j.emit)%j.interval==0 && (s+1)*j.emit<j.t){
        // Lanes must execute the same shuffles even in a partial last tile.
        const float* address=syn+70*32;
        int best=-1; float signal=0;
        for(int base=0;base<g;base+=32){
            int e=base+lane;
            float score=e<g?address[32*g+e]:0;
            #pragma unroll 4
            for(int d=0;d<32;++d){
                float u=__shfl_sync(full,h.trace,d);
                if(e<g) score=fmaf(u,address[d*g+e],score);
            }
            if(e<g && (best<0 || fabsf(score)>fabsf(signal))){
                best=e; signal=score;
            }
        }
        // Shifted addresses and inverted payloads are separate controls.
        // All controls send the same 32 32-bit words on the same schedule.
        if(j.loop==3 && best>=0) best=(best+1)%g;
        unsigned sign=unsigned(signal>=0) ^ unsigned(j.loop==4);
        j.commands[index*32+lane]=best<0 ? ~0u : (unsigned(best)<<1)|sign;
    }
    return 0;
}
