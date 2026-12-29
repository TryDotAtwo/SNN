template <typename Weight>
__device__ float as_float(Weight weight) {
    return weight;
}

template <>
__device__ float as_float(unsigned short weight) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(weight));
    return value;
}

template <typename Weight>
__device__ void update_group(
    const Weight* weights, float* voltage, const unsigned* previous,
    unsigned* next, unsigned* counts, unsigned groups, unsigned axes, unsigned tick
) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned group = thread >> 5;
    const unsigned lane = threadIdx.x & 31;
    const unsigned lane_bit = 1u << lane;
    const unsigned total_neurons = groups * 128;
    const unsigned move[] = {3, 6, 10, 16, 22, 26, 29, 32, 69, 72, 75, 85, 88, 91};
    unsigned spike[4];
    #pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot) {
        spike[slot] = __shfl_sync(0xffffffffu,
            lane == slot ? previous[group * 4 + slot] : 0u, slot);
    }
    const unsigned candidate = group ^ (1u << lane);
    const bool external = lane < axes && candidate < groups;
    unsigned count = 0;
    #pragma unroll
    for (unsigned slot = 0; slot < 4; ++slot) {
        const unsigned node = group * 128 + slot * 32 + lane;
        unsigned hash = (node + 1u) * 0x9e3779b9u ^ (tick + 1u) * 0x85ebca6bu;
        hash = (hash ^ (hash >> 16)) * 0x7feb352du;
        float current = ((hash ^ (hash >> 15)) & 1023u) < 12u ? 1.125f : 0.0f;
        #pragma unroll
        for (unsigned direction = 0; direction < 14; ++direction) {
            const unsigned partner = slot ^ (move[direction] >> 5);
            const unsigned offset = move[direction] & 31u;
            unsigned bits = spike[partner];
            if (direction == 7 && slot < 2 && external) {
                bits = previous[candidate * 4 + partner];
            }
            if (bits & (direction == 7 ? lane_bit : 1u << ((lane + offset) & 31))) {
                current += as_float(weights[direction * total_neurons + node]);
            }
        }
        const float u = fmaf(0.75f, voltage[node], current);
        const bool fired = u >= 1.0f;
        voltage[node] = u - fired;
        const unsigned packed = __ballot_sync(0xffffffffu, fired);
        if (lane == 0) {
            next[group * 4 + slot] = packed;
            count += __popc(packed);
        }
    }
    if (lane == 0) counts[group] += count;
}

#define ENTRY(NAME, TYPE) \
extern "C" __global__ void NAME(const TYPE* weights, float* voltage, \
    const unsigned* previous, unsigned* next, unsigned* counts, \
    unsigned groups, unsigned axes, unsigned tick) { \
    update_group(weights, voltage, previous, next, counts, groups, axes, tick); \
}
ENTRY(lift_fp32, float)
ENTRY(lift_fp16, unsigned short)
