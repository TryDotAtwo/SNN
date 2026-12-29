#include "full_transport.cuh"
#include <cmath>
#include <stdexcept>

namespace full_shd {
namespace {
using namespace shd::full;
constexpr unsigned field_bits = 10;
constexpr unsigned address_shift = 21;

constexpr unsigned remote_flag = 1u << 31;
constexpr unsigned slot_mask = 1023;
__device__ inline float route_gain(const uint32_t* plan,TransportEdge e){
#ifdef SHD_MAST_TOPOLOGY
    // Only the weak topology keeps edges across blocks. Read the immutable
    // address bit atomically because two rows may share the weight fields.
    return (atomicAdd(const_cast<unsigned*>(plan)+e.word,0u)&remote_flag)?.25f:1.f;
#else
    return 1.f;
#endif
}
constexpr int credit_threads = 64;

__host__ __device__ constexpr unsigned field_mask(int shift) {
    return shift == 20 ? 1u : 1023u;
}

// A single writer owns each destination's constrained integer row. Different
// destinations can share the same native descriptor, hence the masked CAS.
__global__ void encode_rows(const TransportRegion* regions, const TransportEdge* edges,
                            const float* master, uint32_t* plan) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= regions_count) return;
    const auto row = regions[roi];
    const int degree = row.end - row.begin;
#if SHD_ROUTE_SCALE == 64
    // One destination per thread. Keep the old ten-bit descriptor fields.
    // Start with independent nearest points, then project excess units out
    // by least incremental squared error. Exact half ties round down.
    if (!degree || edges[row.begin].shift == 20) return;
    unsigned short q[transport_limit];
    int total = 0;
    for (int j = 0; j < degree; ++j) {
        const float x = master[row.begin + j] * SHD_ROUTE_SCALE * route_gain(plan,edges[row.begin+j]);
        const int code = __float2int_ru(x - 0.5f);
        q[j] = code < 1 ? 1 : code;
        total += q[j];
    }
    for (; total > transport_limit * SHD_ROUTE_SCALE; --total) {
        int best = -1;
        float worst = -1.e30f;
        for (int j = 0; j < degree; ++j) {
            const float over = float(q[j]) - master[row.begin + j] * SHD_ROUTE_SCALE * route_gain(plan,edges[row.begin+j]);
            if (q[j] > 1 && over >= worst) { worst = over; best = j; }
        }
        --q[best];
    }
#else
    unsigned char q[transport_limit];
    for (int j = 0; j < degree; ++j) q[j] = 1;
    for (int total = degree; total < transport_limit; ++total) {
        int best = -1;
        float improvement = 0.5f;
        for (int j = 0; j < degree; ++j) {
            const int k = row.begin + j;
            if (edges[k].shift == 20) continue;
            const float residual = master[k] - q[j];
            // Largest residual gives largest improvement in squared error.
            // Exact half-integer ties round down; edge order breaks other ties.
            if (residual > improvement) { best = j; improvement = residual; }
        }
        if (best < 0) break;
        ++q[best];
    }
#endif
    for (int j = 0; j < degree; ++j) {
        const TransportEdge edge = edges[row.begin + j];
        if (edge.shift == 20) continue;
        const unsigned bits = field_mask(edge.shift) << edge.shift;
        unsigned* address = plan + edge.word;
        unsigned old = atomicCAS(address, 0u, 0u);
        for (;;) {
            const unsigned next = (old & ~bits) | (unsigned(q[j]) << edge.shift);
            if (old == next) break;
            const unsigned seen = atomicCAS(address, old, next);
            if (seen == old) break;
            old = seen;
        }
    }
}

__global__ void accumulate_receipts(const TransportRegion* regions, const TransportEdge* edges,
                                    const uint32_t* plan, FullTransport trace, const float* d_current,
                                    const float* gain, unsigned ticks, float inv_scale, float* portal_error,
                                    float* edge_grad) {
    const int roi = blockIdx.y;
    const int tick = blockIdx.x;
    const int lane = threadIdx.x;
    const TransportRegion dst = regions[roi];
    if (lane >= dst.end - dst.begin) return;
    const int id = dst.begin + lane;
    const TransportEdge e = edges[id];
    const unsigned receipt = trace.observed[size_t(tick) * warps * transport_slots + e.slot];
    const unsigned publication = receipt >> transport_count_bits;
    if (publication == 0) return;  // Includes the initial zero in every mailbox.
    const unsigned source_tick = publication - 1;
    const unsigned q = (plan[e.word] >> e.shift) & field_mask(e.shift);
    const float gain_value = gain ? __half2float(__float2half_rn(gain[roi])) : 1.f;
    float base = d_current[size_t(tick) * regions_count + roi] * inv_scale * region_gain;
#ifdef SHD_EI
    base*=ei_edge_sign(e.source,plan+e.word/transport_plan_stride*transport_plan_stride);
#endif
    // The derivative of a portal count is one for each of the 30 portal
    // spikes, even when its observed mask is silent. The later surrogate
    // applies the source neuron's threshold slope. Repeated receipts add.
    if (portal_error && source_tick >= trace.tick_origin && source_tick - trace.tick_origin < ticks) {
        const size_t src = size_t(source_tick - trace.tick_origin) * regions_count + e.source;
        const float weight = e.shift == 20 ? route_gain(plan,e) : float(q) / SHD_ROUTE_SCALE;
        atomicAdd(portal_error + src, base * gain_value * weight);
    }

    if (edge_grad && e.shift != 20) {
        // Straight-through gradient is with respect to the physical FP32
        // coefficient. Encoding and decoding scale factors cancel.
        const float spike_count = float(receipt & transport_count_mask);
        atomicAdd(edge_grad + id, base * gain_value * spike_count * route_gain(plan,e));
    }

}
}  // namespace

TransportMap transport_map(const shd::full::Graph& graph, const std::vector<uint32_t>& plan) {
    using namespace shd::full;
    if (plan.size() < size_t(warps) * transport_plan_stride)
        throw std::invalid_argument("incomplete native transport plan");
    TransportMap map;
    map.regions.resize(regions_count);
    map.edges.resize(graph.roi_sources.size());
    std::vector<int> physical(warps, -1);
    for (int p = 0; p < warps; ++p) {
        const auto* rec = plan.data() + size_t(p) * transport_plan_stride;
#if defined(SHD_WIDTH_BENCH) && !HYBRID_REGION_SCHEDULER_LAYOUT
        const unsigned local = p % warps_per_block;
#else
        const unsigned local = rec[3] >> 8;
#endif
        if (local >= warps_per_block) throw std::invalid_argument("invalid native schedule");
        const int logical = (p / warps_per_block) * warps_per_block + int(local);
        if (physical[logical] != -1) throw std::invalid_argument("duplicate native scheduled warp");
        physical[logical] = p;
    }
    for (int dst = 0; dst < regions_count; ++dst) {
        const auto& r = graph.regions[dst];
        const int first_word = physical.at(r.warp) * transport_plan_stride;
        const unsigned* rec = plan.data() + first_word;
        const int field = dst - int(rec[1]);
        if (field < 0 || field >= int(rec[0] & 255u) || field > 2)
            throw std::invalid_argument("destination does not belong to scheduled warp");
        const int shift = field * field_bits;
        const int begin = graph.roi_offsets[dst], end = graph.roi_offsets[dst + 1];
        if (end - begin > transport_limit) throw std::invalid_argument("regional row exceeds packed current capacity");
        map.regions[dst] = {begin, end, graph.tensors[r.first_tile].first_cell, r.tiles * tile_cells,
                            graph.cuda_pairs[r.first_pair].first_cell, r.pairs * pair_cells};
        for (int k = begin; k < end; ++k) {
            const int source = graph.roi_sources[k];
            int match = -1;
            for (int j = 0; j < transport_slots; ++j) {
                const unsigned raw = rec[4 + j];
                if (!((raw >> shift) & field_mask(shift))) continue;
                const int slot = int((raw >> address_shift) & slot_mask);
                const int roi = raw & remote_flag ? slot : slot + int(rec[2]);
                if (roi == source) {
                    if (match != -1) throw std::invalid_argument("duplicate native source slot");
                    match = j;
                }
            }
            if (match < 0) throw std::invalid_argument("CSR edge missing from native plan");
            map.edges[k] = {source, r.warp * transport_slots + match, first_word + 4 + match, shift};
        }
    }
    return map;
}

cudaError_t encode_transport(const TransportRegion* regions, const TransportEdge* edges,
                             const float* master, uint32_t* plan, cudaStream_t stream) {
    if (!regions || !edges || !master || !plan) return cudaErrorInvalidValue;
    constexpr int threads = 64;
    encode_rows<<<(shd::full::regions_count + threads - 1) / threads, threads, 0, stream>>>(
        regions, edges, master, plan);
    return cudaGetLastError();
}

cudaError_t transport_credit(const TransportRegion* regions, const TransportEdge* edges,
                             const uint32_t* plan, FullTransport trace, const float* d_current,
                             const float* gain, int ticks, float loss_scale, float* portal_error,
                             float* edge_grad, cudaStream_t stream) {
    if (!regions || !edges || !plan || !trace.observed || !trace.published_masks || !d_current ||
        (!portal_error && !edge_grad) || ticks < 1 || !transport_ticks_valid(unsigned(ticks), trace.tick_origin) ||
        !(loss_scale > 0.f) || !std::isfinite(loss_scale))
        return cudaErrorInvalidValue;
    if (portal_error) {
        const auto status = cudaMemsetAsync(portal_error, 0, transport_mask_words(ticks) * sizeof(float), stream);
        if (status != cudaSuccess) return status;
    }
    accumulate_receipts<<<dim3(ticks, shd::full::regions_count), credit_threads, 0, stream>>>(
        regions, edges, plan, trace, d_current, gain, unsigned(ticks), 1.f / loss_scale, portal_error, edge_grad);
    return cudaGetLastError();
}
}  // namespace full_shd
