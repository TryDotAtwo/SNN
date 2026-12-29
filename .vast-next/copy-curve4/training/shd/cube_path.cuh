#pragma once
// Included in shd_full_cuda.cu after the two output kernels. Delta uses the
// signed change in the input projection. Integral also carries the projection
// so an unmodified sticker retains its learned input even if neurons leak.
#include "cube_octants.cuh"
#include "cube_route_catalog.cuh"
#include "cube_router.cuh"
namespace path25 {
constexpr int n=shape::regions_count, steps=8, ticks=25, frames=steps*ticks;
constexpr int cells=shape::neurons;
constexpr int gate_elements=36*96*96;
// Use the same unlabelled scheduling decisions in training and search.
// Each row is a physical CTA bitset for one move, not a board or a target.
inline int read_event_masks(const char* file,uint64_t (&masks)[36]) {
    std::ifstream in(file);
    int width=0;
    for(auto& m:masks) {
        if(!(in>>std::hex>>m) || !(m&1) || m>>shape::blocks)
            throw std::runtime_error("invalid move mask or missing event block");
        const int count=__builtin_popcountll(m);
        if(width && width!=count) throw std::runtime_error("inconsistent move mask size");
        width=count;
    }
    std::string extra;
    if(in>>extra) throw std::runtime_error("expected 36 move masks");
    return width;
}
static_assert(n==998 && sizeof(CubeBoard)==96 && cube_features==2*n);
inline int local_mode() {
    const char* m=std::getenv("CUBE_LOCAL_MODE");
    if(!m || !std::strcmp(m,"0")) return 0;
    if(!std::strcmp(m,"1")) return 1;
    if(!std::strcmp(m,"2")) return 2;
    if(!std::strcmp(m,"catalog32")) return 3;
    if(!std::strcmp(m,"catalog36")) return 4;
    if(!std::strcmp(m,"shuffle32")) return 5;
    if(!std::strcmp(m,"shuffle36")) return 6;
    throw std::invalid_argument("unknown CUBE_LOCAL_MODE");
}
// A turn touches four octants. Spread the 14 global blocks among the
// 32 specialists in mode 2. Mode 1 omits two opposite octants on the last pass.
__host__ __device__ inline uint64_t patch(int mode,int block) {
    static_assert(shape::blocks==46 && shape::warps_per_block==12);
    constexpr uint64_t all=~0ull;
    int i=block>=40 ? block-39 : block%8;
    if(!mode) return all;
    if(mode>=5) return catalog_shuffled_patch(mode==5?32:36,block);
    if(mode>=3) return catalog_patch(mode==3?32:36,block);
    if(mode==2) {
        i=block*32/46;
        if(i==(block+1)*32/46) return all;
        i%=8;
    }
    return cube_octant(i);
}
inline bool integral() {
    const char* m=std::getenv("CUBE_PATH_MODE");
    if (!m || !std::strcmp(m,"delta")) return false;
    if (std::strcmp(m,"integral")) throw std::invalid_argument("CUBE_PATH_MODE expects delta or integral");
    return true;
}
struct Stimulus {
    float onset;
    bool once;
    bool turns=false;
    float retention=0.f;
    float amplitude=1.f;
};
inline Stimulus stimulus(bool integrated) {
    const char* factor = std::getenv("CUBE_ONSET");
    char* end = nullptr;
    const float onset = factor ? std::strtof(factor, &end) : 0.f;
    if ((factor && (end==factor || *end)) || !std::isfinite(onset) || (!integrated && onset!=0))
        throw std::invalid_argument("CUBE_ONSET requires a finite coefficient and integrated input");
    const char* once = std::getenv("CUBE_EVENT_ONCE");
    Stimulus s{onset, once && !std::strcmp(once,"1")};
    const char* turn=std::getenv("CUBE_TURN");
    s.turns=turn && !std::strcmp(turn,"1");
    if(s.turns) {
        if(!integrated || onset!=0.f || s.once)
            throw std::invalid_argument("turns need integral mode and three regular pulses");
        const char* trace=std::getenv("CUBE_TURN_TRACE");
        if(trace && !std::strcmp(trace,"1")) {
            s.retention=.95f;
            s.amplitude=.25f;
        }
        const char* clear=std::getenv("CUBE_CLEAR_TRACE");
        if(clear && !std::strcmp(clear,"1")) s.retention=0.f;
        std::fprintf(stderr,"turn input retention=%g amplitude=%g\n",s.retention,s.amplitude);
    }
    return s;
}
inline unsigned event_ticks() {
    const char* s=std::getenv("CUBE_EVENT_TICKS");
    const unsigned k=s ? std::atoi(s) : 25;
#if defined(SHD_CUBE_FAST_INFER) && SHD_CUBE_FAST_INFER
    if(k==5 || k==10 || k==15 || k==20) return k;
#endif
    if(k!=25) throw std::invalid_argument("short event windows require FAST_INFER + PATH, 5/10/15/20");
    return k;
}

// The wire format for a child contains only changes. Pack the new event
// (6*sticker + color) and the old color into a 16-bit word.
struct Events {
    uint16_t changes[steps][96];
    uint8_t count[steps], parent[steps];
    uint64_t active[steps];
};
static_assert(sizeof(Events)<2048);
__device__ inline float add_change(const float* w,int r,int pos,int from,int to,float x) {
    return x + (w[(pos*6+to)*n+r] - w[(pos*6+from)*n+r]);
}
#ifdef SHD_CUBE_COUNTS
#if defined(SHD_CUBE_PACKED_CARRY) && SHD_CUBE_PACKED_CARRY
static_assert(cells % 64 == 0);
constexpr size_t v_words = cells/2, s_words = cells/32;
#else
constexpr size_t v_words = cells, s_words = cells;
#endif
constexpr size_t neuron_bytes = sizeof(float)*v_words + sizeof(uint32_t)*s_words;
struct State {
    Device<float> voltage, projection;
    Device<uint32_t> spikes, boxes, relay, counts;
    Device<half> activity;
    void reserve(bool indexed,int layer) {
        const size_t slots=indexed ? (layer ? 0 : 2*steps) : 256;
        if(slots) {
            voltage.resize(slots*v_words);
            spikes.resize(slots*s_words);
        }
        if(indexed) counts.resize(steps*cube_features);
        projection.resize(steps*n);
        boxes.resize(slots*full_shd::native_mailbox_words());
        relay.resize(slots*full_shd::native_forward_relay_words());
        activity.resize(slots*n);
    }
};
// Linear interpolation of the two count curves calibrated on training boards.
// The residual contains spikes that the scalar input current alone cannot predict.
struct Response {
    const float* table=nullptr;
    float residual=0;
    __device__ float2 at(int r,float x) const {
        const float t=fminf(63.f,fmaxf(0.f,(x-table[r])*table[n+r]));
        const int i=min(62,int(t));
        const auto* p=reinterpret_cast<const float2*>(table+2*n)+r*64+i;
        return make_float2(fmaf(t-i,p[1].x-p[0].x,p[0].x),fmaf(t-i,p[1].y-p[0].y,p[0].y));
    }
};
// A separate, supervised event-memory control. Each position emits one of
// six spikes. A move selects one learned presynaptic site per output site.
// Each block gathers from the previous layer; only block 0 saves the spikes.
struct TurnPacket {
    uint8_t initial[96], action[steps], parent[steps];
};
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS)
// These are the low halves of CUDA pair 5 in the first nine native warps.
// Between beam layers the only persistent source is the actual tick-24 ballot.
static_assert(s_words==33120);
__device__ __forceinline__ int event_word(int slot,int group) {
    return slot*s_words+group*60+58;
}
__global__ void turn_synapses(TurnPacket packet,const float* w,const uint32_t* prev,
                              uint32_t* spikes,bool root,bool silence) {
    const int b=blockIdx.x, i=threadIdx.x, d=i/6, c=i%6;
    __shared__ uint32_t src[18];
    if(!root && i<18) src[i]=silence?0u:prev[event_word(packet.parent[b],i)];
    __syncthreads();
    float v=0;
    if(root) v=float(packet.initial[d]==c);
    else {
        w+=(packet.action[b]*96+d)*96;
        #pragma unroll 8
        for(int j=0;j<96;++j) {
            const int bit=j*6+c;
            if((src[bit/32]>>(bit%32))&1u) v+=w[j];
        }
    }
    const uint32_t fired=__ballot_sync(0xffffffffu,v>=.5f);
    if(!(i&31)) spikes[b*18+i/32]=fired;
}
// Read every emitted spike, including empty and multiply active populations.
// There is no winner, decoded color, fallback board or independent state bank.
__global__ void spike_drive(const uint32_t* spikes,const float* weights,half* external) {
    const int b=blockIdx.y,r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n) return;
    float x=weights[576*n+r];
    #pragma unroll
    for(int g=0;g<18;++g) {
        for(uint32_t m=spikes[b*18+g];m;m&=m-1)
            x+=weights[(g*32+__ffs(m)-1)*n+r];
    }
    const int k=b*ticks*n+r;
    external[k]=external[k+10*n]=external[k+20*n]=__float2half_rn(x);
}
struct HeldCounts {
    const shape::Region* regions;
    const unsigned* old_counts;
    unsigned* counts;
    uint8_t parent[steps];
    uint64_t active[steps];
};
// After fitting, a row with a single suprathreshold weight and all others
// zero can be evaluated as a wire. Copy spikes, never choose a color.
template<bool Sparse>
__global__ void spike_compact(TurnPacket packet,const uint8_t* wire,const uint32_t* prev,
                              uint32_t* seed,const float* weights,half* external,bool root,bool silence,
                              HeldCounts held={}) {
    const int b=blockIdx.y,t=threadIdx.x;
    __shared__ uint32_t src[18],next[18];
    if(!root && t<18) src[t]=silence?0u:prev[event_word(packet.parent[b],t)];
    __syncthreads();
    if(t<96) {
        #pragma unroll
        for(int k=0;k<6;++k) {
            const int i=t+96*k, d=i/6, c=i%6;
            bool fire;
            if(root) fire=packet.initial[d]==c;
            else {
                const int j=6*wire[packet.action[b]*96+d]+c;
                fire=(src[j/32]>>(j%32))&1u;
            }
            const uint32_t m=__ballot_sync(0xffffffffu,fire);
            if(!(t&31)) {
                next[i/32]=m;
                if(!blockIdx.x) seed[18*b+i/32]=m;
            }
        }
    }
    __syncthreads();
    const int r=blockIdx.x*blockDim.x+t;
    if(r>=n) return;
    if constexpr(Sparse) {
        const int block=held.regions[r].warp/shape::warps_per_block;
        if(!(held.active[b] & (1ull<<block))) {
            const int from=int(held.parent[b])*cube_features+r,to=b*cube_features+r;
            held.counts[to]=held.old_counts[from];
            held.counts[to+n]=held.old_counts[from+n];
            return;
        }
    }
    float x=weights[576*n+r];
    #pragma unroll
    for(int g=0;g<18;++g)
        for(uint32_t m=next[g];m;m&=m-1)
            x+=weights[(32*g+__ffs(m)-1)*n+r];
    const int k=b*ticks*n+r;
    external[k]=external[k+10*n]=external[k+20*n]=__float2half_rn(x);
}
#endif
__global__ void relay_turn(TurnPacket input, const uint8_t* routing, const uint8_t* prev,
                           uint8_t* current, const float* weights, half* external, bool root,
                           const shape::Region* regions, unsigned* counts, Response response) {
    __shared__ int columns[96];
    const int p=threadIdx.x, b=blockIdx.y;
    if(p<96) {
        const uint8_t onehot=root ? uint8_t(1u<<input.initial[p]) :
            prev[96*int(input.parent[b])+routing[96*int(input.action[b])+p]];
        if(!blockIdx.x) current[96*b+p]=onehot;
        columns[p]=(6*p+__ffs(int(onehot))-1)*n;
    }
    __syncthreads();
    const int r=blockIdx.x*blockDim.x+p;
    if(r>=n) return;
    float x=weights[576*n+r];
    #pragma unroll
    for(int k=0;k<96;++k) x+=weights[columns[k]+r];
    if(response.table) {
        const float2 z=response.at(r,x);
        const int dst=b*cube_features+r;
        counts[dst]=__float2uint_rn(fminf(10.f*regions[r].cells,fmaxf(0.f,z.x)));
        counts[dst+n]=__float2uint_rn(fminf(15.f*regions[r].cells,fmaxf(0.f,z.y)));
    } else {
        const int base=b*ticks*n+r;
        external[base]=external[base+10*n]=external[base+20*n]=__float2half_rn(x);
    }
}
__global__ void prepare(const __grid_constant__ Events events, const float* weights, bool root,
                        bool integrated, const float* prev, float* projection, half* external, Stimulus pulse,
                        const shape::Region* regions,const unsigned* old_counts,unsigned* counts,Response response) {
    const int r=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y;
    if(r>=n) return;
    float x=(root || pulse.turns) ? weights[576*n+r] : integrated ? prev[int(events.parent[b])*n+r] : 0.f;
    const float before=x;
    for(int i=0;i<events.count[b];++i){
        const int word=events.changes[b][i], idx=word>>3;
        if(root || pulse.turns) x+=weights[idx*n+r];
        else x=add_change(weights,r,idx/6,word&7,idx%6,x);
    }
    if(!root && pulse.turns) {
        x*=pulse.amplitude;
        if(pulse.retention) x=fmaf(pulse.retention,prev[int(events.parent[b])*n+r],x);
    }
    if(integrated) projection[b*n+r]=x;
    if(counts && !(events.active[b] & (1ull<<(regions[r].warp/shape::warps_per_block)))) {
        const int src=int(events.parent[b])*cube_features+r, dst=b*cube_features+r;
        if(!response.table) {
            counts[dst]=old_counts[src];
            counts[dst+n]=old_counts[src+n];
        } else {
            float2 z=response.at(r,x);
            if(!root && response.residual>0.f) {
                const float2 old=response.at(r,before);
                z.x+=response.residual*(float(old_counts[src])-old.x);
                z.y+=response.residual*(float(old_counts[src+n])-old.y);
            }
            counts[dst]=__float2uint_rn(fminf(10.f*regions[r].cells,fmaxf(0.f,z.x)));
            counts[dst+n]=__float2uint_rn(fminf(15.f*regions[r].cells,fmaxf(0.f,z.y)));
        }
        return;
    }
    const int base=b*ticks*n+r;
    external[base]=__float2half_rn(root ? x : x+pulse.onset*(x-before));
    external[base+10*n]=external[base+20*n]=__float2half_rn(!root && pulse.once ? 0.f : x);
}
// A single gather for the small pieces of state. The big voltage/spike
// arrays are read directly in the forward kernel at the winning parent index.
__global__ void gather(const __grid_constant__ Events events, int nb,int nr,
                       const uint32_t* boxes,const uint32_t* relay,const half* activity,
                       uint32_t* out_boxes,uint32_t* out_relay,half* out_activity) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x, dst=blockIdx.y, src=events.parent[dst];
    if(i<nb) out_boxes[dst*nb+i]=boxes[src*nb+i];
    else if(i<nb+nr) out_relay[dst*nr+i-nb]=relay[src*nr+i-nb];
    else if(i<nb+nr+n) out_activity[dst*n+i-nb-nr]=activity[src*n+i-nb-nr];
}
#endif
#ifdef SHD_CUBE_TRAIN
#include "cube_event_fit.cuh"
// Build a single contiguous trajectory from the same signed events as the
// search host. Carry FP32 between boards, round only at the neuron boundary.
__global__ void drive(const uint8_t* boards,const float* weights,bool integrated,half* external,int length,
                      Stimulus pulse) {
    const int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n) return;
    float x=weights[576*n+r];
    for(int b=0;b<length;++b) {
        if (b && !integrated) x=0.f;
        const float prior=x;
        if(pulse.turns) x=weights[576*n+r];
        for(int p=0;p<96;++p) {
            const int c=boards[b*96+p];
            if(!b || pulse.turns) x+=weights[(6*p+c)*n+r];
            else {
                const int before=boards[(b-1)*96+p];
                if(before!=c) x=add_change(weights,r,p,before,c,x);
            }
        }
        if(b && pulse.turns) x=fmaf(pulse.retention,prior,pulse.amplitude*x);
        const int base=b*ticks*n+r;
        external[base]=__float2half_rn(b ? x+pulse.onset*(x-prior) : x);
        external[base+10*n]=external[base+20*n]=__float2half_rn(b && pulse.once ? 0.f : x);
    }
}
// Let x_i = b + W state_i. For delta the drives are x_0, x_1-x_0, ...
// so the derivative wrt x_i is g_i - g_{i+1}. For integral, changes
// telescope and the derivative is g_i. Adam then reuses its event reduction.
__global__ void drive_grad(const float* d,float* out,bool integrated,int length,Stimulus pulse) {
    const int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n) return;
    float next=0.f;
    for(int b=length-1;b>=0;--b) {
        const int off=b*ticks*n+r;
        const float g=b && pulse.once ? d[off]/loss_scale : (d[off]+d[off+10*n]+d[off+20*n])/loss_scale;
        if(pulse.turns) {
            // x_0=z_0, x_i=retention*x_(i-1)+amplitude*z_i for i>0.
            const float total=g+next;
            out[b*n+r]=(b ? pulse.amplitude : 1.f)*total;
            next=pulse.retention*total;
            continue;
        }
        // A transient is beta*(x_b - x_{b-1}) at the first tick only.
        const float onset=b ? pulse.onset*(d[off]/loss_scale) : 0.f;
        out[b*n+r]=g+onset-next;
        next=integrated ? onset : g;
    }
}
#endif
} // namespace path25
#ifdef SHD_CUBE_TRAIN
#include "cube_local_train.cuh"
#include "cube_route_train.cuh"
#endif
