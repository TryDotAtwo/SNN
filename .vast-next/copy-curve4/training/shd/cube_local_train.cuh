#pragma once
// Included after cube_path.cuh's path25 namespace in training builds.
namespace path25 {
static_assert(ticks == 25 && steps == 8 && threads % 32 == 0);

// The native schedule may reorder compute warps only within a block.
__device__ __forceinline__ int local_block(const shape::Region& region) {
    return region.warp / shape::warps_per_block;
}

// One sticker per grid row. Keep all six colours together and never touch
// the bias at column 288. Reapply after Adam so an export is also masked.
__global__ void mask_local_input(int mode, const shape::Region* regions, float* weights) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, p = blockIdx.y;
    if (r >= n || (patch(mode, local_block(regions[r])) & (uint64_t(1) << p))) return;
    #pragma unroll
    for (int c = 0; c < 6; ++c) weights[(6*p+c)*n+r] = 0.f;
}

// One warp per physical block. Bit 0 forces a fresh result at every mixed
// segment boundary. Subsequent bits track changes inside this block's patch.
__global__ void local_refresh(int mode, const uint8_t* boards, int length, unsigned* active) {
    const int block = blockIdx.x, lane = threadIdx.x;
    const uint64_t allowed = patch(mode, block);
    unsigned mask = 1u;
    for (int s = 1; s < length; ++s) {
        const uint8_t* cur = boards + s*48;
        const uint8_t* prev = cur - 48;
        bool changed = cur[lane] != prev[lane] && (allowed & (uint64_t(1) << lane));
        if (lane < 16 && cur[lane+32] != prev[lane+32])
            changed |= (allowed & (uint64_t(1) << (lane+32))) != 0;
        if (__any_sync(0xffffffffu, changed)) mask |= 1u << s;
    }
    if (!lane) active[block] = mask;
}

// A refresh owns the interval up to (but excluding) the next refresh.
__device__ __forceinline__ int local_end(unsigned mask, int step, int length) {
    int end = step + 1;
    while (end < length && !(mask & (1u << end))) ++end;
    return end;
}

// Read the tape only for active regions. Fan each result out to all of its
// consumers before project() overwrites those rows with readout adjoints.
__global__ void local_rates(const half* tape, const shape::Region* regions, full_shd::Thresholds thresholds,
                            const unsigned* active, int length, float* rows) {
    const int r = blockIdx.x, s = blockIdx.y, k = blockIdx.z;
    const auto region = regions[r];
    const unsigned mask = active ? active[local_block(region)] : ~0u;
    if (!(mask & (1u << s))) return;
    const int count = k ? 15 : 10;
    const int tensor_count = region.tiles * shape::tile_cells;
    const int warp_base = region.warp * shape::cells_per_warp;
    const int tensor_base = warp_base + (region.first_tile % shape::tiles_per_warp) * shape::tile_cells;
    const int cuda_base = warp_base + shape::tensor_cells
                        + (region.first_pair % shape::pairs_per_warp) * shape::pair_cells;
    tape += size_t(s*ticks + 10*k)*cells;
    unsigned sum = 0;
    for (int i = threadIdx.x; i < region.cells; i += threads) {
        const int cell = i < tensor_count ? tensor_base + i : cuda_base + i - tensor_count;
        const half cutoff = full_shd::threshold_half(thresholds, full_shd::threshold_module(cell));
        for (int t = 0; t < count; ++t) sum += __hge(tape[t*cells+cell], cutoff);
    }
    __shared__ unsigned partial[threads/32];
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!(threadIdx.x & 31)) partial[threadIdx.x/32] = sum;
    __syncthreads();
    if (!threadIdx.x) {
        unsigned spikes = 0;
        for (int w = 0; w < threads/32; ++w) spikes += partial[w];
        const float rate = readout_gain * float(spikes) / float(region.cells * count);
        const int end = local_end(mask, s, length);
        for (int j = s; j < end; ++j) rows[j*cube_features + k*n + r] = rate;
    }
}

// Transpose of local_rates. Skipped windows get zero direct readout loss,
// but the continuous reverse sweep still carries recurrent credit through them.
__global__ void local_adjoint(const float* rows, const shape::Region* regions,
                              const unsigned* active, int length, float* error) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, k = blockIdx.z;
    if (r >= n) return;
    const auto region = regions[r];
    const unsigned mask = active[local_block(region)];
    const int count = k ? 15 : 10;
    float sum = 0.f;
    if (mask & (1u << s)) {
        const int end = local_end(mask, s, length);
        for (int j = s; j < end; ++j) sum += rows[j*cube_features + k*n + r];
    }
    const float g = sum * readout_gain / float(region.cells * count);
    for (int t = 0; t < count; ++t) error[(s*ticks + 10*k + t)*n+r] = g;
}
} // namespace path25
