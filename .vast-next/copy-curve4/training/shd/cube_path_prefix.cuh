#pragma once
// Included after cube_path.cuh in shd_full_cuda.cu. One block per
// (board, region). Read the tape once for all five readout horizons.
#ifdef SHD_CUBE_TRAIN
namespace path25 {
__global__ void prefix_counts(const half* tape, const shape::Region* regions,
                              full_shd::Thresholds thresholds, unsigned* counts) {
    static_assert(ticks == 25 && threads % 32 == 0);
    constexpr int warps = threads / 32;
    const int r = blockIdx.x, board = blockIdx.y;
    const auto region = regions[r];
    const int tensor_count = region.tiles * shape::tile_cells;
    const int warp_base = region.warp * shape::cells_per_warp;
    const int tensor_base = warp_base + (region.first_tile % shape::tiles_per_warp) * shape::tile_cells;
    const int cuda_base = warp_base + shape::tensor_cells
                        + (region.first_pair % shape::pairs_per_warp) * shape::pair_cells;
    tape += size_t(board) * ticks * cells;
    unsigned bins[5] = {};
    for (int i = threadIdx.x; i < region.cells; i += threads) {
        const int cell = i < tensor_count ? tensor_base + i : cuda_base + i - tensor_count;
        const half cutoff = full_shd::threshold_half(thresholds, full_shd::threshold_module(cell));
        #pragma unroll
        for (int t = 0; t < ticks; ++t)
            bins[t / 5] += __hge(tape[t * cells + cell], cutoff);
    }
    __shared__ unsigned totals[5][warps];
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        const unsigned sum = __reduce_add_sync(0xffffffffu, bins[b]);
        if (!(threadIdx.x & 31)) totals[b][threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (!threadIdx.x) {
        unsigned spikes[5] = {};
        #pragma unroll
        for (int b = 0; b < 5; ++b) {
            #pragma unroll
            for (int w = 0; w < warps; ++w) spikes[b] += totals[b][w];
        }
        // Same intervals as cube_prefix_rates: [0,10), [10,25), [0,5),
        // [10,15), [10,20). No count can cross a board boundary.
        unsigned* out = counts + board * 5 * n + r;
        out[0]   = spikes[0] + spikes[1];
        out[n]   = spikes[2] + spikes[3] + spikes[4];
        out[2*n] = spikes[0];
        out[3*n] = spikes[2];
        out[4*n] = spikes[2] + spikes[3];
    }
}
} // namespace path25
#endif
