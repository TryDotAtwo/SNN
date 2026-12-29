// One vertex per (local tick, region). A publication at sender tick p+1
// carries the spike of tick p. Receiver and sender clocks need not agree.
__device__ __forceinline__ int producer(RegionalAdjoints a,int t,TransportEdge edge,int count){
    unsigned tag=a.trace.observed[(size_t(t)*warps)*transport_slots+edge.slot]>>transport_count_bits;
    if(!tag || tag<=a.trace.tick_origin)return -1;
    unsigned src=tag-1-a.trace.tick_origin;
    return src<unsigned(count)?int(src*regions_count+edge.source):-1;
}
__global__ void build_dependencies(RegionalAdjoints a,int ticks){
    int r=blockIdx.x,t=blockIdx.y;
    if(!t&&!threadIdx.x){
        a.cursor[r]=ticks-1;
        if(!r)*a.remaining=ticks*regions_count;
    }
    auto row=a.routes[r];
    for(int i=row.begin+threadIdx.x;i<row.end;i+=blockDim.x){
        int src=producer(a,t,a.edges[i],ticks);
        if(src>=0)atomicAdd(a.pending+src,1);
    }
}
// Kernel boundaries separate reads of pending from decrements by consumers.
// The cursor enforces the within-region voltage and adaptation recurrence.
__global__ void ready_regions(RegionalAdjoints a){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=regions_count)return;
    int t=a.cursor[r];
    bool ready=t>=0&&a.pending[t*regions_count+r]==0;
    a.active[r]=ready?t:-1;
    if(ready){a.cursor[r]=t-1;atomicSub(a.remaining,1);}
}
__global__ void release_sources(RegionalAdjoints a,int ticks,float inverse_scale){
    int r=blockIdx.x,t=a.active[r];
    if(t<0)return;
    auto row=a.routes[r];
    float gain=__half2float(__float2half_rn(a.dynamics.incoming_gain[r]));
    float base=a.current[t*regions_count+r]*inverse_scale*region_gain;
    for(int i=row.begin+threadIdx.x;i<row.end;i+=blockDim.x){
        auto edge=a.edges[i];
        int src=producer(a,t,edge,ticks);
        if(src<0)continue;
        unsigned q=(a.plan[edge.word]>>edge.shift)&1023u;
        float weight=edge.shift==20?1.f:float(q)/SHD_ROUTE_SCALE;
#ifdef SHD_EI
        weight*=ei_edge_sign(edge.source,a.plan+edge.word/transport_plan_stride*transport_plan_stride);
#endif
#ifdef SHD_MAST_TOPOLOGY
        if(edge.shift==20 && (a.plan[edge.word]>>31))weight=.25f;
#endif
        atomicAdd(a.credit+src,base*gain*weight);
        atomicSub(a.pending+src,1);
    }
}
