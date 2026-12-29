#ifndef SCALE_SHARED_EDGES
#define SCALE_SHARED_EDGES 6
#endif

enum class ScaleMode { Independent, Self, Peer, Packed, Eager, SharedWeights, Lane, LanePadded, LanePair };

template<unsigned Warps, ScaleMode Mode>
__device__ __forceinline__ void scale_block(
    const float* __restrict__ weights, unsigned* __restrict__ result,
    unsigned groups, unsigned ticks, unsigned stimulus
) {
    constexpr bool exchange = Mode != ScaleMode::Independent;
    constexpr bool pack = Mode == ScaleMode::Packed || Mode == ScaleMode::SharedWeights;
    constexpr unsigned dimensions = Warps == 4 ? 2 : Warps == 8 ? 3 : Warps == 16 ? 4 : 5;
    constexpr bool nibbles = Mode == ScaleMode::Lane || Mode == ScaleMode::LanePadded || Mode == ScaleMode::LanePair;
    constexpr bool byte_mailbox = nibbles && Warps == 32;
    constexpr unsigned words = nibbles ? LANES / BRIDGE_LANE_STRIDE : (pack ? SLOTS / 2 : SLOTS);
    constexpr unsigned shared_edges = Mode == ScaleMode::SharedWeights ? SCALE_SHARED_EDGES
                                : (byte_mailbox ? SCALE_SHARED_EDGES : 0);
    constexpr unsigned even_lanes = 0x55555555u;
    constexpr unsigned block_threads = Warps * LANES;
    constexpr unsigned moves[] = { /*MOVES*/ };
    static_assert((1u << dimensions) == Warps && SLOTS == 4 && LANES == 32, "unsupported layout");
    static_assert(BRIDGE_MOVE == LANES && BRIDGE_LANE_STRIDE == 2 && shared_edges <= BRIDGE_INDEX,
                  "bridge must be a register-resident edge connecting paired slots");

    // The host passes complete connected blocks. The guard is uniform across a block.
    const unsigned first = blockIdx.x * Warps;
    if (first + Warps > groups) return;
    const unsigned thread = threadIdx.x;
    const unsigned lane = thread % LANES;
    const unsigned warp = thread / LANES;
    const unsigned group = first + warp;
    const unsigned node_base = group * NODES + lane;
    const unsigned slot_lane = lane / BRIDGE_LANE_STRIDE;
    // Rotate the byte index independently of the graph axis. This separates
    // lanes on opposite sides of a peer boundary into different shared banks.
    const unsigned mailbox_lane = byte_mailbox && Mode == ScaleMode::LanePadded
        ? (slot_lane + 2u) % words : slot_lane;
    unsigned peer[SLOTS / 2];
    #pragma unroll
    for (unsigned pair = 0; pair < SLOTS / 2; ++pair) {
        const unsigned edge_id = pair * (LANES / BRIDGE_LANE_STRIDE) + slot_lane;
        const unsigned axis = edge_id * dimensions / LANES;
        peer[pair] = Mode == ScaleMode::Self ? warp : (warp ^ (1u << axis));
    }

    extern __shared__ unsigned block_scale_shared[];
    // Separate read and write pages avoid a second barrier between timesteps.
    constexpr unsigned page_bytes = Warps * words * (byte_mailbox ? sizeof(unsigned char) : sizeof(unsigned));
    float* shared_w = reinterpret_cast<float*>(block_scale_shared + 2 * page_bytes / sizeof(unsigned));
    float register_w[SLOTS][DEGREE - shared_edges];
    #pragma unroll
    for (unsigned s = 0; s < SLOTS; ++s) {
        #pragma unroll
        for (unsigned e = 0; e < DEGREE; ++e) {
            const auto weight_index = (static_cast<unsigned long long>(group) * DEGREE + e) * NODES
                                      + s * LANES + lane;
            const float value = weights[weight_index];
            if (e < shared_edges) shared_w[(s * shared_edges + e) * block_threads + thread] = value;
            else register_w[s][e - shared_edges] = value;
        }
    }

    float voltage[SLOTS] = {};
    unsigned count[SLOTS] = {};
    unsigned packed[SLOTS] = {};
    unsigned local_nibble = 0;
    for (unsigned tick = 0; tick < ticks; ++tick) {
        unsigned bridge[SLOTS] = {};
        if (exchange) {
            unsigned* page = block_scale_shared + (tick & 1u) * (page_bytes / sizeof(unsigned));
            unsigned char* bytes = reinterpret_cast<unsigned char*>(page);
            if (nibbles) {
                if (lane % BRIDGE_LANE_STRIDE == 0) {
                    const unsigned address = warp * words + mailbox_lane;
                    if (byte_mailbox) bytes[address] = static_cast<unsigned char>(local_nibble);
                    else page[address] = local_nibble;
                }
            } else if (lane == 0) {
                #pragma unroll
                for (unsigned k = 0; k < words; ++k) {
                    if (pack) {
                        // Each bridge uses only even lanes. Two slots fit losslessly in one word.
                        page[words * warp + k] = (packed[2*k] & even_lanes)
                                                  | ((packed[2*k+1] & even_lanes) << 1);
                    } else {
                        page[words * warp + k] = packed[k];
                    }
                }
            }
            __syncthreads();
            if (byte_mailbox && Mode == ScaleMode::LanePair) {
                #pragma unroll
                for (unsigned p = 0; p < SLOTS / 2; ++p) {
                    unsigned nibble = local_nibble;
                    if (lane % BRIDGE_LANE_STRIDE == 0) {
                        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(bytes + words * peer[p] + slot_lane));
                        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(nibble) : "r"(address) : "memory");
                    }
                    bridge[2*p] = (nibble >> (2*p)) & 1u;
                    bridge[2*p+1] = (nibble >> (2*p+1)) & 1u;
                }
            } else {
                #pragma unroll
                for (unsigned s = 0; s < SLOTS; ++s) {
                    if (nibbles) {
                        unsigned nibble = local_nibble;
                        if (lane % BRIDGE_LANE_STRIDE == 0) {
                            const unsigned address = peer[s / 2] * words + mailbox_lane;
                            nibble = byte_mailbox ? unsigned(bytes[address]) : page[address];
                        }
                        bridge[s] = (nibble >> s) & 1u;
                    } else if (lane % BRIDGE_LANE_STRIDE == 0) {
                        const unsigned word = page[words * peer[s / 2] + (pack ? s / 2 : s)];
                        const unsigned shift = lane + (pack ? s % 2 : 0);
                        bridge[s] = (word >> shift) & 1u;
                    } else {
                        bridge[s] = (packed[s] >> lane) & 1u;
                    }
                }
            }
        }
        const bool local_active = Mode == ScaleMode::Eager ||
                                  ((packed[0] | packed[1] | packed[2] | packed[3]) != 0);
        unsigned next[SLOTS];
        unsigned next_nibble = 0;
        #pragma unroll
        for (unsigned s = 0; s < SLOTS; ++s) {
            const unsigned node = node_base + s * LANES;
            unsigned hash = (node + 1u) * NODE_HASH ^ (tick + 1u) * TICK_HASH;
            hash = (hash ^ (hash >> MIX_SHIFT)) * MIX_HASH;
            float input = ((hash ^ (hash >> FINAL_SHIFT)) % STIMULUS_LEVELS) < stimulus ? PULSE : 0.0f;
            if (local_active) {
                #pragma unroll
                for (unsigned e = 0; e < DEGREE; ++e) {
                    const unsigned source_slot = s ^ (moves[e] / LANES);
                    const unsigned offset = moves[e] % LANES;
                    const unsigned source_lane = (lane + offset) % LANES;
                    const bool active = exchange && e == BRIDGE_INDEX
                        ? bridge[source_slot] != 0 : (packed[source_slot] & (1u << source_lane)) != 0;
                    if (active) {
                        if (e < shared_edges) input += shared_w[(s * shared_edges + e) * block_threads + thread];
                        else input += register_w[s][e - shared_edges];
                    }
                }
            } else if (exchange && bridge[s ^ (BRIDGE_MOVE / LANES)]) {
                input += register_w[s][BRIDGE_INDEX - shared_edges];
            }
            const float updated = fmaf(LEAK, voltage[s], input);
            const bool fired = updated >= THRESHOLD;
            voltage[s] = updated - fired;
            count[s] += fired;
            if (nibbles) next_nibble |= unsigned(fired) << s;
            next[s] = __ballot_sync(0xffffffffu, fired);
        }
        #pragma unroll
        for (unsigned s = 0; s < SLOTS; ++s) packed[s] = next[s];
        if (nibbles) local_nibble = next_nibble;
    }
    #pragma unroll
    for (unsigned s = 0; s < SLOTS; ++s) {
        const unsigned long long node = static_cast<unsigned long long>(node_base) + s * LANES;
        result[2 * node] = __float_as_uint(voltage[s]);
        result[2 * node + 1] = count[s];
    }
}

#define SCALE_ENTRY(W, NAME, MODE) \
extern "C" __global__ __launch_bounds__(W * LANES) void scale_##NAME##_##W( \
    const float* weights, unsigned* result, unsigned groups, unsigned ticks, unsigned stimulus \
) { scale_block<W, ScaleMode::MODE>(weights, result, groups, ticks, stimulus); }

#define SCALE_SIZE(W) \
SCALE_ENTRY(W, independent, Independent) \
SCALE_ENTRY(W, self, Self) \
SCALE_ENTRY(W, peer, Peer) \
SCALE_ENTRY(W, packed, Packed) \
SCALE_ENTRY(W, eager, Eager) \
SCALE_ENTRY(W, weights_shared, SharedWeights) \
SCALE_ENTRY(W, lane, Lane) \
SCALE_ENTRY(W, lane_padded, LanePadded) \
SCALE_ENTRY(W, lane_pair, LanePair)

SCALE_SIZE(4)
SCALE_SIZE(8)
SCALE_SIZE(16)
SCALE_SIZE(32)
