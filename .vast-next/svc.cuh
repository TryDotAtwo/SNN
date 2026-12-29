#pragma once

#include "hybrid_ring_config.cuh"
#include "region_matched.hpp"
#include "region_relay_device.cuh"

#ifndef HYBRID_REGION_SHARED_EDGE_WORDS
#define HYBRID_REGION_SHARED_EDGE_WORDS 0
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_WORDS
#define HYBRID_REGION_SHARED_TENSOR_WORDS 2
#endif
#ifndef HYBRID_REGION_MMA_BEFORE_RECEIVE
#define HYBRID_REGION_MMA_BEFORE_RECEIVE 2
#endif
#ifndef HYBRID_REGION_SHARED_TENSOR_BIAS
#define HYBRID_REGION_SHARED_TENSOR_BIAS 0
#endif
#ifndef HYBRID_REGION_GAIN_LOG2
#define HYBRID_REGION_GAIN_LOG2 11
#endif
#ifndef HYBRID_REGION_TICK_UNROLL
#define HYBRID_REGION_TICK_UNROLL 1
#endif
#ifndef HYBRID_REGION_SCHEDULER_LAYOUT
#define HYBRID_REGION_SCHEDULER_LAYOUT 0
#endif
#ifndef HYBRID_REGION_COUNT_MAILBOXES
#define HYBRID_REGION_COUNT_MAILBOXES 0
#endif
#ifndef HYBRID_REGION_LDMATRIX_WEIGHTS
#define HYBRID_REGION_LDMATRIX_WEIGHTS 0
#endif
#ifndef HYBRID_REGION_PACK_CURRENT
#define HYBRID_REGION_PACK_CURRENT 0
#endif
#ifndef HYBRID_REGION_TILE_ROTATION
#define HYBRID_REGION_TILE_ROTATION 0
#endif
#ifndef HYBRID_REGION_CUDA_EPILOGUE
#define HYBRID_REGION_CUDA_EPILOGUE 0
#endif
#ifndef HYBRID_REGION_LATTICE_RETURN_PAIRS
#define HYBRID_REGION_LATTICE_RETURN_PAIRS 0
#endif
#define HYBRID_REGION_PRAGMA_IMPL(args) _Pragma(#args)
#define HYBRID_REGION_PRAGMA(args) HYBRID_REGION_PRAGMA_IMPL(args)

namespace region_snn_inference {
// Every warp participates once per episode boundary. Different call sites
// for the relay warp and compute warps require the non-aligned PTX form.
__device__ __forceinline__ void episode_boundary(unsigned* boxes,unsigned length) {
    asm volatile("barrier.sync 1;" ::: "memory");
    for(unsigned i=threadIdx.x;i<length;i+=blockDim.x)boxes[i]=0;
    asm volatile("barrier.sync 1;" ::: "memory");
}
using namespace region_snn;
constexpr int tiles = region_graph::tensor_tiles_per_warp;
#ifndef HYBRID_REGION_PACK_CUDA_SPIKES
#define HYBRID_REGION_PACK_CUDA_SPIKES 0
#endif
#ifndef HYBRID_REGION_FUSE_CUDA_PAIRS
#define HYBRID_REGION_FUSE_CUDA_PAIRS 0
#endif
#ifndef HYBRID_REGION_CUDA_WEIGHT_VECTOR
#define HYBRID_REGION_CUDA_WEIGHT_VECTOR 0
#endif
constexpr bool fuse_cuda_pairs = HYBRID_REGION_FUSE_CUDA_PAIRS != 0;
constexpr int cuda_weight_vector = HYBRID_REGION_CUDA_WEIGHT_VECTOR;
static_assert(cuda_weight_vector >= 0 && cuda_weight_vector <= 2);
constexpr bool pack_cuda_spikes = HYBRID_REGION_PACK_CUDA_SPIKES != 0;
constexpr int groups = region_graph::cuda_groups_per_warp;
constexpr int pairs = groups / 2;
constexpr int lattice_return_pairs = HYBRID_REGION_LATTICE_RETURN_PAIRS;
static_assert(lattice_return_pairs >= 0 && lattice_return_pairs <= pairs);
static_assert(!lattice_return_pairs || (fuse_cuda_pairs && !pack_cuda_spikes));
constexpr int inputs = region_graph::matched_cuda_inputs;
constexpr int warps = region_graph::compute_warp_count;
constexpr int blocks = region_graph::compute_block_count;
constexpr int block_warps = region_graph::compute_warps_per_block;
constexpr int scheduler_layout = HYBRID_REGION_SCHEDULER_LAYOUT;
constexpr bool count_mailboxes = HYBRID_REGION_COUNT_MAILBOXES != 0;
constexpr bool ldmatrix_weights = HYBRID_REGION_LDMATRIX_WEIGHTS != 0;
constexpr int pack_current = HYBRID_REGION_PACK_CURRENT;
constexpr int tile_rotation = HYBRID_REGION_TILE_ROTATION;
constexpr int cuda_epilogue = HYBRID_REGION_CUDA_EPILOGUE;
constexpr int block_threads = 32 * block_warps;
constexpr int tensor_cells = tiles * 128;
constexpr int cells = tensor_cells + groups * 32;
constexpr int weight_stride = tiles * 256 + tensor_cells + groups * (inputs + 2) * 32;
constexpr int plan_stride = 68;
constexpr int shared_only = -2;
constexpr int publish_only = -3;
constexpr unsigned current_bits = 10;
constexpr unsigned current_limit = (1u << current_bits) - 1;
constexpr unsigned route_slot_shift = 2 * current_bits + 1;
constexpr unsigned route_slot_limit = (1u << (31 - route_slot_shift)) - 1;
constexpr unsigned route_multiplier_mask = (1u << route_slot_shift) - 1;
static_assert(region_graph::roi_count - 1 <= route_slot_limit);
constexpr unsigned remote_flag = 0x80000000u;
constexpr unsigned max_regions_per_block = region_graph::max_regions_per_block;
constexpr size_t compute_plan_words = size_t(plan_stride) * warps;
constexpr unsigned relay_plan_stride = 1 + relay_detail::source_capacity;
constexpr unsigned relay_mailbox_words = max_regions_per_block + region_graph::roi_count + block_warps;
constexpr int portal_lanes = region_graph::matched_portal_lanes;
constexpr bool clique = region_graph::matched_local_portal_clique;
static_assert(!count_mailboxes || !clique);
static_assert(!scheduler_layout || block_warps == 12);
constexpr int tensor_fanin = region_graph::matched_tensor_fanin;
constexpr int shared_edges = HYBRID_REGION_SHARED_EDGE_WORDS;
constexpr int shared_tensor = HYBRID_REGION_SHARED_TENSOR_WORDS;
constexpr bool shared_tensor_bias = HYBRID_REGION_SHARED_TENSOR_BIAS != 0;
constexpr int shared_tile_words = shared_tensor + (shared_tensor_bias ? 2 : 0);
constexpr int early_tiles = HYBRID_REGION_MMA_BEFORE_RECEIVE;
constexpr unsigned shared_parameter_words = block_threads * (shared_edges + tiles * shared_tile_words);
constexpr size_t shared_bytes = sizeof(unsigned) * (shared_parameter_words + max_regions_per_block);

constexpr int gain_log2 = HYBRID_REGION_GAIN_LOG2;
static_assert(gain_log2 >= 7 && gain_log2 <= 14);
constexpr float scale = 1.f / (1u << gain_log2);
static_assert(portal_lanes >= 1 && portal_lanes <= 32);
static_assert(tensor_fanin >= 1 && tensor_fanin <= 16);
static_assert(shared_edges >= 0 && shared_edges <= pairs * inputs);
static_assert(shared_tensor >= 0 && shared_tensor <= 4);
static_assert(!shared_tensor_bias || shared_tensor == 0 || shared_tensor == 2);
static_assert(!ldmatrix_weights || (shared_tensor == 4 && !shared_tensor_bias));
static_assert(pack_current >= 0 && pack_current <= 2);
static_assert(tile_rotation >= 0 && tile_rotation <= 3);
static_assert(cuda_epilogue >= 0 && cuda_epilogue <= 2);
static_assert(early_tiles >= 0 && early_tiles <= tiles);
static_assert(!lattice_return_pairs || !shared_tensor_bias);

__device__ __forceinline__ bool exact_lattice_weight(unsigned bits, int max_units) {
    const __half2 h = fast_warp::unpack_half2(bits);
    const float2 f = __half22float2(h);
    const float a = f.x * 64.0f, b = f.y * 64.0f;
    return fabsf(a) <= max_units && fabsf(b) <= max_units &&
           a == truncf(a) && b == truncf(b);
}

__device__ __forceinline__ unsigned select_bias(unsigned mask, unsigned spiked, unsigned resting) {
    unsigned result;
    asm("lop3.b32 %0,%1,%2,%3,0xca;" : "=r"(result) : "r"(mask), "r"(spiked), "r"(resting));
    return result;
}

template<int Regions>
__host__ __device__ constexpr int pair_region(int pair) {
    return (pair < (Regions - 1) * (pairs / Regions)) ? pair / (pairs / Regions) : Regions - 1;
}

template<int Regions>
__host__ __device__ constexpr int tensor_slot(int pair) {
    const int region = pair_region<Regions>(pair);
    return 2 * (tiles / Regions) * region + pair - (pairs / Regions) * region;
}

template<int Regions>
__device__ __forceinline__ int edge_bundle_first(int pair) {
    return pair > 0 && tensor_slot<Regions>(pair - 1) / 2 == tensor_slot<Regions>(pair) / 2
        ? pair - 1 : pair;
}

template<int Regions>
__device__ __forceinline__ int edge_bundle_count(int first) {
    return first + 1 < pairs && tensor_slot<Regions>(first) / 2 == tensor_slot<Regions>(first + 1) / 2
        ? 2 : 1;
}

template<int Regions>
__host__ __device__ constexpr int next_tile(int tile) {
    return (tile + 1) % (tiles / Regions) == 0 ? tile + 1 - tiles / Regions : tile + 1;
}

template<int Regions, int Rotation>
__host__ __device__ constexpr int traversal_tile(int step) {
    if constexpr (Rotation == 0) {
        return step;
    } else {
        constexpr int span = tiles / Regions;
        const int region = step / span;
        const int region_pairs = region == Regions - 1 ? pairs - (Regions - 1) * (pairs / Regions)
                                                       : pairs / Regions;
        // Option 2 begins after the last tile with an attached CUDA pair.
        const int first = Rotation == 1 ? 1 : Rotation == 2 ? (region_pairs + 1) / 2 : span - 1;
        return region * span + (step % span + first) % span;
    }
}

__device__ __forceinline__ unsigned read_packet(unsigned route, bool poll,
                                                const unsigned* local, const uint32_t* global) {
    const bool remote = (route & remote_flag) != 0;
    const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
    const auto local_addr = reinterpret_cast<std::uintptr_t>(local) + sizeof(uint32_t) * slot;
    const auto global_addr = reinterpret_cast<std::uintptr_t>(global) + sizeof(uint32_t) * mailbox_word_offset<false>(slot);
    const auto addr = remote ? global_addr : local_addr;
    const int active = route != 0 && (!remote || poll);
    unsigned value = 0;
    // A generic address selects the shared or global mailbox in one instruction.
    asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0;"
                 "@p ld.relaxed.gpu.u32 %0,[%2]; }"
                 : "+r"(value) : "r"(active), "l"(addr) : "memory");
    return value;
}

__device__ __forceinline__ unsigned mirror_address(unsigned route, const unsigned* local) {
    const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
    const unsigned offset = (route & remote_flag) ? max_regions_per_block : 0;
    return static_cast<unsigned>(__cvta_generic_to_shared(local + offset + slot));
}

__device__ __forceinline__ unsigned read_mirror(unsigned address) {
    unsigned value;
    asm volatile("ld.relaxed.cta.shared.u32 %0,[%1];"
                 : "=r"(value) : "r"(address) : "memory");
    return value;
}

constexpr int svc_sum=2; constexpr bool svc_io=true;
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

constexpr size_t relay_shared_bytes=4*(shared_parameter_words+svc_words); // Its regions share the warp's lanes,
// while each region's Tensor ring stays inside it.
template<int Regions, bool Trace, bool SecondRow, bool Relay, full_shd::ThresholdAccess Access, full_shd::LeakAccess Decay, bool RegionalDynamics>
__device__ __forceinline__ void update(const float* weights, const uint32_t* plan,
                                      uint32_t* global_boxes, const __half* external, uint32_t* spike_counts,
                                      unsigned ticks, int period, uint32_t* final_current,
                                      unsigned* shared, const __half* packed_thresholds, const __half* packed_leaks) {
    using namespace fast_warp;
    constexpr int vector = Relay ? cuda_weight_vector : 0;
    constexpr int rotate = Relay ? tile_rotation : 0;
    constexpr int epilogue = Relay ? cuda_epilogue : 0;
    static_assert(vector == 0 || (inputs == 2 && shared_edges % inputs == 0));
    static_assert(vector != 2 || (fuse_cuda_pairs && shared_edges == pairs * inputs));
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = scheduler_layout ? blockIdx.x * block_warps + (plan[3] >> 8)
        : (Relay ? blockIdx.x * block_warps + threadIdx.x / 32 : (blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const full_shd::InferenceValues<Access> thresholds(packed_thresholds, warp);
    const full_shd::InferenceValues<Decay> leaks(packed_leaks, warp);
    using JointParameters = full_shd::JointModuleParameters<RegionalDynamics>;
    const JointParameters joint_modules(warp);
    const float* slab=weights+size_t(warp)*(weight_stride/2);
             const unsigned* fpairs=reinterpret_cast<const unsigned*>(slab);
             static_assert(weight_stride==6144 && !shared_tensor_bias);
    const float* tensor_bias = slab + tiles * 256;
    const float* cuda_weights = tensor_bias + tensor_cells;
    const float* cuda_bias = cuda_weights + groups * inputs * 32;
    const float* return_weights = cuda_bias + groups * 32;
    const unsigned first_roi = plan[1];
    const unsigned first_slot = first_roi - plan[2];
    const unsigned route_a = plan[4 + lane];
    const unsigned route_b = SecondRow ? plan[36 + lane] : 0;
#if SHD_ROUTE_SCALE == 64
    constexpr bool fine_current = RegionalDynamics;
#else
    constexpr bool fine_current = false;
#endif
    constexpr bool wide_current = fine_current || (Relay && pack_current == 2 && Regions <= 2);
    constexpr unsigned current_stride = wide_current ? 16 : current_bits;
    const auto route_multiplier = [](unsigned route) {
        const unsigned weights = route & route_multiplier_mask;
        if constexpr (wide_current)
            return (weights & current_limit) |
                   ((weights << (16 - current_bits)) & (current_limit << 16));
        return weights;
    };
    const unsigned multiplier_a = route_multiplier(route_a);
    const unsigned multiplier_b = route_multiplier(route_b);
    const unsigned publish_routes = plan[0] >> 8;
    const unsigned* const inboxes = shared + shared_parameter_words;
    auto* const mailboxes = shared + shared_parameter_words;
    const unsigned mirror_a = Relay ? mirror_address(route_a, inboxes) : 0;
    const unsigned mirror_b = Relay && SecondRow ? mirror_address(route_b, inboxes) : 0;
    volatile unsigned* const cache = shared + threadIdx.x;
    auto* const edge_cache = shared + tiles * shared_tile_words * block_threads;
    // ROI count can differ between warps in the same CTA. A bundled cache
    // therefore uses a private contiguous slab for each owning warp.
    auto* const warp_edge_cache = edge_cache +
        (vector == 2 ? (threadIdx.x / 32) * 32 * pairs * inputs : 0);
    RowWeights rows[tiles];
    [[maybe_unused]] SpikeTile bias[tiles];
    unsigned last_lo=0,last_hi=0;
    const auto previous_tile=[&](int id){
        SpikeTile s;
        const unsigned a=(id<8?last_lo:last_hi)>>(2*(id&7));
        s.b[0]=(a & 0x10001u)*0x3c00u;
        s.b[1]=((a>>1)&0x10001u)*0x3c00u;
        return s;
    };
    __half2 voltage[tiles][2] = {};
    __half2 extra_w[pairs][inputs], extra_bias[pairs], extra_return[pairs];
    __half2 extra_v[pairs] = {}, extra_spikes[pack_cuda_spikes ? 1 : pairs] = {};
    // Two 16-bit flag banks, one per half of a half2 pair. Values stay exactly
    // 0 or 1; 0x3c00 is the binary16 representation of one.
    static_assert(pairs <= 16);
    unsigned packed_extra = 0;

    #pragma unroll
    for (int m = 0; m < tiles; ++m) {
        const uint4 row=reinterpret_cast<const uint4*>(fpairs)[32*m+lane];
        rows[m]={{row.x,row.y,row.z,row.w}};
        if constexpr (Relay && lattice_return_pairs) {
            #pragma unroll
            for (int word = 0; word < 4; ++word)
                if (!exact_lattice_weight(rows[m].a[word], 8)) asm volatile("trap;");
        }
        if constexpr (shared_tensor_bias) {
            auto* const tile_cache = shared + (m * block_threads + threadIdx.x) * shared_tile_words;
            #pragma unroll
            for (int word = 0; word < shared_tensor; ++word)
                tile_cache[word] = rows[m].a[word];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = (4 * m + 2 * p) * 32 + lane;
                tile_cache[shared_tensor + p] = pack_half2(__floats2half2_rn(tensor_bias[i], tensor_bias[i + 32]));
            }
        } else if constexpr (Relay && ldmatrix_weights) {
            auto* const fragments = shared + 4 * (m * block_threads + (threadIdx.x & ~31u));
            #pragma unroll
            for (int word = 0; word < 4; ++word)
                fragments[32 * word + lane] = rows[m].a[word];
        } else if constexpr (Relay && shared_tensor == 4) {
            const unsigned address = static_cast<unsigned>(
                __cvta_generic_to_shared(shared + 4 * (m * block_threads + threadIdx.x)));
            asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};" :: "r"(address),
                         "r"(rows[m].a[0]), "r"(rows[m].a[1]), "r"(rows[m].a[2]), "r"(rows[m].a[3]) : "memory");
        } else {
            #pragma unroll
            for (int word = 0; word < shared_tensor; ++word)
                cache[(m * shared_tensor + word) * block_threads] = rows[m].a[word];
        }
        if constexpr (!shared_tensor_bias) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i = (4 * m + 2 * p) * 32 + lane;
                bias[m].b[p]=fpairs[(48+2*m+p)*32+lane];
                if constexpr (Relay && lattice_return_pairs)
                    if (!exact_lattice_weight(bias[m].b[p], 72)) asm volatile("trap;");
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < pairs; ++g) {
        #pragma unroll
        for (int e = 0; e < inputs; ++e) {
            const __half2 weight = unpack_half2(fpairs[(72+2*g+e)*32+lane]);
            if (g * inputs + e < shared_edges) {
                if constexpr (vector == 2) {
                    const int start = edge_bundle_first<Regions>(g);
                    const int count = edge_bundle_count<Regions>(start);
                    warp_edge_cache[(start * 32 + count * lane + g - start) * inputs + e]
                        = pack_half2(weight);
                } else if constexpr (vector == 1) {
                    edge_cache[(g * block_threads + threadIdx.x) * inputs + e]
                        = pack_half2(weight);
                } else {
                    cache[(tiles * shared_tile_words + g * inputs + e) * block_threads] = pack_half2(weight);
                }
            } else {
                extra_w[g][e] = weight;
            }
        }
        extra_bias[g] = unpack_half2(fpairs[(84+g)*32+lane]);
        extra_return[g] = unpack_half2(fpairs[(90+g)*32+lane]);
        if (Relay && g < lattice_return_pairs) {
            if (!exact_lattice_weight(pack_half2(extra_return[g]), 8)) asm volatile("trap;");
            const int slot = tensor_slot<Regions>(g);
            // The bounded 1/64 lattice makes this addition, and all subsequent
            // MMA partials, exact. Keep the spiked bias in the return register.
            extra_return[g] = __hadd2(extra_return[g], unpack_half2(bias[slot / 2].b[slot % 2]));
        }
    }

    const __half2 one = __float2half2_rn(1.f);
    const bool send_global = Relay || period > 0 || period == publish_only;
    const bool read_global = period > 0;
    
    full_shd::PackedRegionDynamics region_parameters[Regions];
    half activity[Regions] = {}; unsigned cue=0;
    if constexpr (RegionalDynamics) {
        #pragma unroll
        for (int region = 0; region < Regions; ++region)
            region_parameters[region] = full_shd::inference_region_dynamics(first_roi + region);
    }
    // Keep one mailbox sample and one spike update per logical tick.
#if HYBRID_REGION_TICK_UNROLL > 1
    HYBRID_REGION_PRAGMA(unroll HYBRID_REGION_TICK_UNROLL)
#endif
    
#ifdef SHD_SERVICE_STATS
    unsigned fresh=0,empty=0,prior=0;
#endif
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned event_lo=0, event_hi=0;
        if(!(tick&31u)){
            
        }
        static_assert(relay_detail::forward_output);
        if(tick && !(tick&31u)){
            if(lane==0) {
                unsigned* flag=mailboxes+max_regions_per_block+region_graph::roi_count+threadIdx.x/32;
                ring_store(static_cast<unsigned>(__cvta_generic_to_shared(flag)),1);
            }
            episode_boundary(mailboxes,svc_slots);
            #pragma unroll
            for(int i=0;i<Regions;i++)activity[i]=__float2half(0.f);
            #pragma unroll
            for(int m=0;m<tiles;m++){
                last_lo=last_hi=0;
                #pragma unroll
                for(int p=0;p<2;p++)voltage[m][p]=__float2half2_rn(0.f);
            }
            packed_extra=0;
            #pragma unroll
            for(int g=0;g<pairs;g++){
                extra_v[g]=__float2half2_rn(0.f);
                if constexpr(!pack_cuda_spikes)extra_spikes[g]=__float2half2_rn(0.f);
            }
        }
        unsigned my_mask[Regions] = {};
        if(!(tick&31u))cue=lane<Regions*8 ? mailboxes[svc_slots+(lane&7)*max_regions_per_block+first_slot+lane/8] : 0;
        if (Relay || period != 0 || clique) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const int pair = (pairs / Regions) * region;
                const bool fired = lane < portal_lanes &&
                    (pack_cuda_spikes ? ((packed_extra >> pair) & 1u) != 0 : (pack_half2(extra_spikes[pair]) & 0xffffu) != 0);
                if constexpr (Relay && count_mailboxes)
                    my_mask[region] = __reduce_add_sync(0xffffffffu, static_cast<unsigned>(fired));
                else
                    my_mask[region] = __ballot_sync(0xffffffffu, fired);
                if ((Relay || period != 0) && lane == 0) {
                    const unsigned addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(mailboxes + first_slot + region));
                    ring_store(addr, my_mask[region]);
                    if ((!Relay || !relay_detail::forward_output) && send_global && ((publish_routes >> region) & 1u))
                        publish_global<Relay>(global_boxes, first_roi + region, my_mask[region]);
                }
            }
        }
        unsigned raw_a = 0, raw_b = 0;
        if constexpr (Relay) {
            
            
        } else if (period != 0) {
            const bool poll = read_global && (tick & (period - 1u)) == 0;
            raw_a = read_packet(route_a, poll, inboxes, global_boxes);
            if constexpr (SecondRow) raw_b = read_packet(route_b, poll, inboxes, global_boxes);
        }
        const auto recurrence = [&](int tile, SpikeTile source) {
            RowWeights w;
            SpikeTile drive;
            if constexpr (shared_tensor_bias) {
                w = rows[tile];
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                    shared + (tile * block_threads + threadIdx.x) * shared_tile_words));
                if constexpr (shared_tensor == 0) {
                    asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                 : "=r"(drive.b[0]), "=r"(drive.b[1]) : "r"(address) : "memory");
                } else {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                 : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(drive.b[0]), "=r"(drive.b[1])
                                 : "r"(address) : "memory");
                }
            } else if constexpr (Relay && ldmatrix_weights) {
                // Each group of eight lanes supplies the eight row addresses of one 8x8 fragment.
                const unsigned index = 4 * (tile * block_threads + (threadIdx.x & ~31u)) +
                                       (lane >> 3) * 32 + (lane & 7u) * 4;
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared + index));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(w.a[2]), "=r"(w.a[3])
                             : "r"(address) : "memory");
            } else if constexpr (Relay && shared_tensor == 4) {
                const unsigned address = static_cast<unsigned>(
                    __cvta_generic_to_shared(shared + 4 * (tile * block_threads + threadIdx.x)));
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                             : "=r"(w.a[0]), "=r"(w.a[1]), "=r"(w.a[2]), "=r"(w.a[3])
                             : "r"(address) : "memory");
            } else {
                w = rows[tile];
                #pragma unroll
                for (int word = 0; word < shared_tensor; ++word)
                    w.a[word] = cache[(tile * shared_tensor + word) * block_threads];
            }
            if constexpr (!shared_tensor_bias) drive = bias[tile];
            if constexpr (Relay && lattice_return_pairs) {
                #pragma unroll
                for (int g = 0; g < lattice_return_pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile)
                        drive.b[slot % 2] = select_bias(pack_half2(extra_spikes[g]),
                                                       pack_half2(extra_return[g]), drive.b[slot % 2]);
                }
            }
            add_half_synapses(drive, w, source);
            return drive;
        };
        // Execute independent MMA before consuming the mailbox loads.
        SpikeTile warmed[early_tiles ? early_tiles : 1];
        #pragma unroll
        for (int m = 0; m < early_tiles; ++m) {
            const int tile = traversal_tile<Regions, rotate>(m);
            warmed[m] = recurrence(tile, previous_tile(next_tile<Regions>(tile)));
        }
        // Each target fits in 10 bits even if all neighboring portals fire.
        const unsigned spikes_a = Relay && count_mailboxes ? raw_a : __popc(raw_a);
        const unsigned spikes_b = Relay && count_mailboxes ? raw_b : __popc(raw_b);
        const auto incoming_sum=read_sum(mailboxes,threadIdx.x/32);
        const unsigned packed_current=unsigned(incoming_sum);
#ifdef SHD_SERVICE_STATS
        unsigned seq=unsigned(incoming_sum>>48);
        if(!(tick&31))prior=0;
        fresh+=seq!=prior && seq!=0; empty+=!seq; prior=seq;
        if(tick+1==ticks && !lane)arrivals[warp]=make_uint2(fresh,empty);
#endif
        __half2 current[Regions];
        if constexpr (fine_current) {
            // 34 * 64 * 30 = 65280. No carry into the neighboring half.
            static_assert(Regions <= 3 && portal_lanes <= 30);
            #pragma unroll
            for (int region = 0; region < (Regions < 2 ? 1 : 2); ++region) {
                const unsigned count = (packed_current >> (16 * region)) & 65535u;
                current[region] = __float2half2_rn(float(count) * (scale / 64.f));
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
            }
            if constexpr (Regions == 3) {
                // A third target has a one-bit weight and retains its unit gain.
                const unsigned count=unsigned(incoming_sum>>32)&65535u;
                current[2] = __float2half2_rn(float(count) * scale);
                if constexpr (Trace)
                    if (lane == 0 && tick + 1 == ticks) final_current[first_roi + 2] = count;
            }
        } else {
        if constexpr (Relay && pack_current) {
            #pragma unroll
            for (int region = 0; region < Regions; region += 2) {
                constexpr unsigned anchor = (25u - gain_log2) << 10;
                unsigned counts = packed_current >> (region * current_stride);
                if constexpr (!wide_current) {
                    const unsigned lower = counts & current_limit;
                    const unsigned upper = region + 1 < Regions
                        ? (counts << (16 - current_bits)) & (current_limit << 16) : 0;
                    counts = lower | upper;
                }
                const __half2 pair = __hsub2(unpack_half2(counts | (anchor * 0x00010001u)),
                                            unpack_half2(anchor * 0x00010001u));
                current[region] = __low2half2(pair);
                if (region + 1 < Regions) current[region + 1] = __high2half2(pair);
            }
        }
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            const unsigned count = (packed_current >> (region * current_stride)) & current_limit;
            if constexpr (!Relay || !pack_current) current[region] = __float2half2_rn(float(count) * scale);
            if constexpr (Trace)
                if (lane == 0 && tick + 1 == ticks) final_current[first_roi + region] = count;
        }
        }
        if constexpr (RegionalDynamics) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
#if !defined(SHD_INFERENCE_ADAPTATION_ABLATION) || !SHD_INFERENCE_ADAPTATION_ABLATION
                const unsigned count = Relay && count_mailboxes ? my_mask[region] : __popc(my_mask[region]);
#endif
                const auto params = region_parameters[region];
#if !defined(SHD_INFERENCE_ADAPTATION_ABLATION) || !SHD_INFERENCE_ADAPTATION_ABLATION
                activity[region] = full_shd::update_adaptation(activity[region], params.adapt_decay, count);
#endif
                const unsigned selected_cue=__shfl_sync(0xffffffffu,cue,region*8+(tick&7));
                const half drive=__ushort_as_half((tick&24u)?0:selected_cue);
#if SHD_INFERENCE_ADAPTATION_ABLATION == 2
                current[region] = __half2half2(__hadd(__low2half(current[region]), drive));
#elif SHD_INFERENCE_ADAPTATION_ABLATION == 1
                current[region] = __half2half2(__hfma(params.incoming_gain, __low2half(current[region]), drive));
#else
                current[region] = __half2half2(full_shd::apply_regional_drive(params, __low2half(current[region]),
                                                                         drive, activity[region]));
#endif
            }
        } else if (external != nullptr) {
            #pragma unroll
            for (int region = 0; region < Regions; ++region) {
                const __half drive = external[size_t(tick) * region_graph::roi_count + first_roi + region];
                current[region] = __hadd2(current[region], __halves2half2(drive, drive));
            }
        }
        __half2 old_extra[pack_cuda_spikes || fuse_cuda_pairs ? 1 : pairs];
        const unsigned previous_extra = packed_extra;
        if constexpr (pack_cuda_spikes) packed_extra = 0;
        const auto update_cuda_pair = [&](int g, SpikeTile source0, SpikeTile source1,
                                          unsigned loaded0 = 0, unsigned loaded1 = 0) {
            const int region = pair_region<Regions>(g);
            const int slot = tensor_slot<Regions>(g);
            __half2 sum = __hadd2(extra_bias[g], current[region]);
            if constexpr (clique) {
                if (g == (pairs / Regions) * region && lane < portal_lanes) {
                    const unsigned count = __popc(my_mask[region]) - ((my_mask[region] >> lane) & 1u);
                    sum = __halves2half2(__hadd(__low2half(sum), __float2half_rn(float(count) * scale)),
                                        __high2half(sum));
                }
            }
            if constexpr (vector == 1) {
                if (g * inputs < shared_edges) {
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                        edge_cache + (g * block_threads + threadIdx.x) * inputs));
                    asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                 : "=r"(loaded0), "=r"(loaded1) : "r"(address) : "memory");
                }
            }
            #pragma unroll
            for (int e = 0; e < inputs; ++e) {
                const SpikeTile source = e == 0 ? source0 : source1;
                __half2 weight;
                if (g * inputs + e < shared_edges) {
                    if constexpr (vector != 0)
                        weight = unpack_half2(e == 0 ? loaded0 : loaded1);
                    else
                        weight = unpack_half2(cache[(tiles * shared_tile_words + g * inputs + e) * block_threads]);
                } else {
                    weight = extra_w[g][e];
                }
                sum = __hfma2(weight, unpack_half2(source.b[slot % 2]), sum);
            }

            const auto cuda_values = joint_modules.cuda_pair(g);
            const __half2 v = __hfma2(JointParameters::active ? cuda_values.leak : leaks.cuda_pair(g), extra_v[g], sum);
            const __half2 cuda_cutoff = JointParameters::active ? cuda_values.threshold : thresholds.cuda_pair(g);
            const unsigned fired = __hge2_mask(v, cuda_cutoff);
            event_hi |= fired & (0x10001u << (8+g));
            if constexpr (RegionalDynamics)
                extra_v[g] = full_shd::reset_voltage(v, cuda_cutoff, region_parameters[region].reset_mix, fired);
            else extra_v[g] = unpack_half2(pack_half2(v) & ~fired);
            if constexpr (pack_cuda_spikes) packed_extra |= (fired & 0x00010001u) << g;
            else extra_spikes[g] = unpack_half2(Relay && g < lattice_return_pairs
                                               ? fired : (pack_half2(one) & fired));
        };
        if constexpr (!fuse_cuda_pairs) {
            #pragma unroll
            for (int g = 0; g < pairs; ++g) {
                const int tile = tensor_slot<Regions>(g) / 2;
                if constexpr (!pack_cuda_spikes) old_extra[g] = extra_spikes[g];
                update_cuda_pair(g, previous_tile(tile), previous_tile(next_tile<Regions>(tile)));
            }
        }
        #pragma unroll
        for (int region = 0; region < Regions; ++region) {
            constexpr int span = tiles / Regions;
            // Only the last tile needs a copy of its source from before this tick.
            const SpikeTile first = previous_tile(traversal_tile<Regions, rotate>(region * span));
            #pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const int step = region * span + offset;
                const int tile = traversal_tile<Regions, rotate>(step);
                const SpikeTile next = offset + 1 == span ? first : previous_tile(next_tile<Regions>(tile));
                const SpikeTile old = previous_tile(tile);
                SpikeTile drive = step < early_tiles ? warmed[step] : recurrence(tile, next);
                [[maybe_unused]] unsigned bundle[4];
                const auto advance_cuda_pair = [&](int g) {
                    if constexpr (vector == 2) {
                        const int start = edge_bundle_first<Regions>(g);
                        const int count = edge_bundle_count<Regions>(start);
                        if (g == start) {
                            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                                warp_edge_cache + (start * 32 + count * lane) * inputs));
                            if (count == 2) {
                                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                                             : "=r"(bundle[0]), "=r"(bundle[1]), "=r"(bundle[2]), "=r"(bundle[3])
                                             : "r"(address) : "memory");
                            } else {
                                asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                                             : "=r"(bundle[0]), "=r"(bundle[1]) : "r"(address) : "memory");
                            }
                        }
                        const int word = (g - start) * inputs;
                        update_cuda_pair(g, old, next, bundle[word], bundle[word + 1]);
                    } else {
                        update_cuda_pair(g, old, next);
                    }
                };
                #pragma unroll
                for (int g = 0; g < pairs; ++g) {
                    const int slot = tensor_slot<Regions>(g);
                    if (slot / 2 == tile) {
                        const __half2 dst = unpack_half2(drive.b[slot % 2]);
                        const __half2 previous = pack_cuda_spikes ?
                            unpack_half2(((previous_extra >> g) & 0x00010001u) * 0x3c00u) :
                            (fuse_cuda_pairs ? extra_spikes[g] : old_extra[g]);
                        if constexpr (fuse_cuda_pairs && epilogue == 0) advance_cuda_pair(g);
                        if (!Relay || g >= lattice_return_pairs)
                            drive.b[slot % 2] = pack_half2(__hfma2(extra_return[g], previous, dst));
                        if constexpr (fuse_cuda_pairs && epilogue == 1) advance_cuda_pair(g);
                    }
                }
                const auto tile_values = joint_modules.tensor(tile);
                const __half2 tile_threshold = JointParameters::active ? tile_values.threshold : thresholds.tensor(tile);
                const __half2 tile_leak = JointParameters::active ? tile_values.leak : leaks.tensor(tile);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const __half2 input = __hadd2(unpack_half2(drive.b[p]), current[region]);
                    const __half2 v = __hfma2(tile_leak, voltage[tile][p], input);
                    const unsigned mask = RegionalDynamics ? __hge2_mask(v, tile_threshold) : 0;
                    const __half2 fired = RegionalDynamics ? unpack_half2(mask & pack_half2(one)) : __hge2(v, tile_threshold);
                    if constexpr (RegionalDynamics)
                        voltage[tile][p] = full_shd::reset_voltage(v, tile_threshold, region_parameters[region].reset_mix, mask);
                    else voltage[tile][p] = __hfma2(__hneg2(v), fired, v);
                    
                    // The low bit of the FP16 exponent distinguishes 1.0 from 0.0 in each half.
                    if(2*tile+p<16) event_lo |= mask & (0x10001u << ((2*tile+p)&15));
             else event_hi |= mask & (0x10001u << ((2*tile+p)&15));
                }
                if constexpr (fuse_cuda_pairs && epilogue == 2) {
                    #pragma unroll
                    for (int g = 0; g < pairs; ++g)
                        if (tensor_slot<Regions>(g) / 2 == tile) advance_cuda_pair(g);
                }
            }
        }
        last_lo=event_lo;last_hi=event_hi; if ((tick&31u) >= 8) {
            static_assert(cells==1920);
            const unsigned j=(2*lane+1)*(30/Regions);
            const unsigned base=(tick-8-8*(tick>>5))*region_graph::roi_count+first_roi;
            unsigned out=0;
            // Tile and CUDA spans are multiples of 32, so the two shuffles
            // serve all regions in this warp.
            unsigned lo=__shfl_sync(0xffffffffu,event_lo,j&31);
            unsigned hi=__shfl_sync(0xffffffffu,event_hi,j&31);
            #pragma unroll
            for(int r=0;r<Regions;r++){
                unsigned cell=j<1536/Regions?j+r*(1536/Regions):
                    j+1536-1536/Regions+r*(384/Regions);
                unsigned bit=((cell>>6)&15)+((cell>>1)&16);
                unsigned picked=__ballot_sync(0xffffffffu,((cell<1024?lo:hi)>>bit)&1u);
                if(lane==r)out=picked;
            }
            if(lane<Regions)mailboxes[io_output+((tick&31)-8)*max_regions_per_block+first_slot+lane]=out;
        }
    }
}

template<bool Trace, bool Relay = false, full_shd::ThresholdAccess Access = full_shd::ThresholdAccess::Fixed, full_shd::LeakAccess Decay = full_shd::LeakAccess::Fixed, bool RegionalDynamics = false>
__global__ void kernel(const float* weights, const uint32_t* plans, uint32_t* boxes,
                       const __half* external, uint32_t* spike_counts, unsigned ticks, int poll,
                       uint32_t* counts, uint32_t* sweeps, const __half* packed_thresholds, const __half* packed_leaks) {
    extern __shared__ __align__(16) unsigned region_shared[];
    const unsigned warp = Relay ? blockIdx.x * block_warps + threadIdx.x / 32
                                : (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const uint32_t* plan = plans + size_t(warp) * plan_stride;
    auto* const mailboxes = region_shared + shared_parameter_words;
    auto* const mirrors = mailboxes + max_regions_per_block;
    auto* const done = mirrors + region_graph::roi_count;
    if constexpr (Relay) {
        for (unsigned slot = threadIdx.x; slot < svc_slots; slot += blockDim.x) mailboxes[slot] = 0;
    } else if (threadIdx.x < max_regions_per_block) {
        mailboxes[threadIdx.x] = 0;
    }
    const unsigned io_first=plans[blockIdx.x*block_warps*plan_stride+2];
    const unsigned io_count=(blockIdx.x+1==blocks?region_graph::roi_count:
        plans[(blockIdx.x+1)*block_warps*plan_stride+2])-io_first;
    if constexpr(svc_io){
        unsigned l=threadIdx.x&31;
        if(threadIdx.x/32==block_warps+svc_sum+1 && l<io_count){
            #pragma unroll
            for(int k=0;k<8;k++)mailboxes[svc_slots+k*max_regions_per_block+l]=
                __half_as_ushort(external[k*region_graph::roi_count+io_first+l]);
        }
    }
    __syncthreads();
    const unsigned local_warp = threadIdx.x / 32;
    if constexpr (Relay) {
        if(local_warp>block_warps){
        if(local_warp<=block_warps+svc_sum)aggregate(local_warp-block_warps-1,plans,mailboxes,done,ticks);
        else if constexpr(svc_io)service_io(external,spike_counts,mailboxes,io_first,io_count,ticks);
        return;
    }
    if (local_warp == block_warps) {
            auto* const block_sweeps = sweeps ? sweeps + blockIdx.x : nullptr;
            if (poll == 1) {
                const uint32_t* sources = plans + compute_plan_words + size_t(blockIdx.x) * relay_plan_stride;
                unsigned first = 0, count = 0;
                if constexpr (relay_detail::forward_output) {
                    first = plans[blockIdx.x * block_warps * plan_stride + 2];
                    const unsigned end = blockIdx.x + 1 == blocks ? region_graph::roi_count
                        : plans[(blockIdx.x + 1) * block_warps * plan_stride + 2];
                    count = end - first;
                }
                for(unsigned t=0;t<ticks;t+=32){
                    relay(sources + 1, sources[0], boxes+(t>>5)*mailbox_word_offset<true>(region_graph::roi_count),
                          mirrors,done,block_sweeps,mailboxes,first,count);
                    if(t+32<ticks){
                        // Cooperative launch guarantees simultaneous residency.
                        // Only the relay warp coordinates independent example boundaries.
                        unsigned* flags=boxes+(ticks>>5)*mailbox_word_offset<true>(region_graph::roi_count)
                            +(t>>5)*gridDim.x;
                        unsigned lane=threadIdx.x&31;
                        if(!lane)asm volatile("st.release.gpu.global.u32 [%0],1;"::"l"(flags+blockIdx.x):"memory");
                        __syncwarp();
                        for(;;){
                            unsigned ready=1;
                            for(unsigned j=lane;j<gridDim.x;j+=32){
                                unsigned f;
                                asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(f):"l"(flags+j):"memory");
                                ready&=f;
                            }
                            if(__all_sync(0xffffffffu,ready))break;
                        }
                        episode_boundary(mailboxes,svc_slots);
                    }
                }
            } else if (block_sweeps && (threadIdx.x & 31u) == 0) {
                *block_sweeps = 0;
            }
            if constexpr(svc_io)asm volatile("barrier.sync 2;":::"memory");
            return;
        }
    }
    // A warp chooses its route count once, before entering the local tick loop.
    const bool second_row = (plan[3] & 0xffu) == 2;
    const unsigned regions = plan[0] & 0xffu;
    if (region_graph::desktop_layout && regions == 1) {
        update<1,Trace,false,Relay,Access,Decay,RegionalDynamics>(weights,plan,boxes,external,spike_counts,ticks,poll,counts,region_shared,packed_thresholds,packed_leaks);
    } else if (regions == 3) {
        if (second_row)
            update<3,Trace,true,Relay,Access,Decay,RegionalDynamics>(weights,plan,boxes,external,spike_counts,ticks,poll,counts,region_shared,packed_thresholds,packed_leaks);
        else
            update<3,Trace,false,Relay,Access,Decay,RegionalDynamics>(weights,plan,boxes,external,spike_counts,ticks,poll,counts,region_shared,packed_thresholds,packed_leaks);
    } else if (second_row) {
        update<2,Trace,true,Relay,Access,Decay,RegionalDynamics>(weights,plan,boxes,external,spike_counts,ticks,poll,counts,region_shared,packed_thresholds,packed_leaks);
    } else {
        update<2,Trace,false,Relay,Access,Decay,RegionalDynamics>(weights,plan,boxes,external,spike_counts,ticks,poll,counts,region_shared,packed_thresholds,packed_leaks);
    }
    if constexpr (Relay) {
        if ((threadIdx.x & 31u) == 0) {
            const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(done + local_warp));
            fast_warp::ring_store(address, 1);
        }
        if constexpr(svc_io)asm volatile("barrier.sync 2;":::"memory");
    }
}
} // namespace region_snn_inference


