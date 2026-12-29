#include "desktop46/region_snn.cu"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

enum class Pulse { tensor_to_cuda, cuda_to_tensor };

int check_singletons() {
    namespace snn = region_snn;
    constexpr int lane_count = 32;
    constexpr int tile_cells = region_graph::tensor_tile_cells;
    constexpr size_t matrix_words = 16 * 16;
    const auto mode = dispatch(true, false);  // Production relay kernel.
    if (!launchable(mode)) {
        std::fprintf(stderr, "production cooperative kernel does not fit\n");
        return 2;
    }

    std::vector<uint32_t> plan(plan_words);
    if (const int error = region_build_plan(plan.data(), plan.size())) return error;
    std::vector<bool> singleton(snn::warps);
    unsigned singletons = 0;
    for (int w = 0; w < snn::warps; ++w) {
        auto* row = plan.data() + size_t(w) * snn::plan_stride;
        singleton[w] = (row[0] & 0xffu) == 1;
        singletons += unsigned(singleton[w]);
        // Keep all addresses, warp ownership and route-row dispatch intact.
        for (int i = 4; i < snn::plan_stride; ++i) row[i] &= ~snn::route_multiplier_mask;
    }
    if (!singletons) {
        std::fprintf(stderr, "no singleton warp in selected layout\n");
        return 3;
    }

    State state(true);
    state.prepare(plan.data());
    DeviceBuffer<float> device_weights(size_t(snn::warps) * snn::weight_stride), voltage(total_cells);
    DeviceBuffer<uint32_t> spikes(total_cells);
    std::vector<uint32_t> observed(total_cells);
    for (Pulse pulse : {Pulse::tensor_to_cuda, Pulse::cuda_to_tensor}) {
        std::vector<float> weights(size_t(snn::warps) * snn::weight_stride, 0.0f);
        for (int w = 0; w < snn::warps; ++w) {
            if (!singleton[w]) continue;
            auto* matrices = weights.data() + size_t(w) * snn::weight_stride;
            auto* tensor_bias = matrices + snn::tiles * matrix_words;
            auto* cuda_weights = tensor_bias + snn::tensor_cells;
            auto* cuda_bias = cuda_weights + snn::groups * snn::inputs * lane_count;
            auto* returns = cuda_bias + snn::groups * lane_count;
            if (pulse == Pulse::tensor_to_cuda) {
                std::fill_n(tensor_bias, tile_cells, 1.25f);
                std::fill_n(matrices + (snn::tiles - 1) * matrix_words, matrix_words, 0.125f);
                std::fill_n(cuda_weights, lane_count, 1.25f);
            } else {
                std::fill_n(cuda_bias, lane_count, 1.25f);
                std::fill_n(returns, lane_count, 1.25f);
            }
        }
        CUDA(cudaMemcpy(device_weights.data, weights.data(), weights.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
        for (unsigned ticks : {1u, 2u}) {
            state.clear_boxes();
            CUDA(cudaMemsetAsync(spikes.data, 0xff, total_cells * sizeof(uint32_t), nullptr));
            launch(mode, device_weights.data, state.plan.data, state.boxes.data,
                   voltage.data, spikes.data, ticks, snn::publish_only, nullptr);
            CUDA(cudaMemcpy(observed.data(), spikes.data, total_cells * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
            size_t count = 0;
            for (size_t i = 0; i < total_cells; ++i) {
                const size_t w = i / snn::cells;
                const int cell = int(i % snn::cells);
                const bool group0 = cell >= snn::tensor_cells && cell < snn::tensor_cells + lane_count;
                const bool last_tile = cell >= snn::tensor_cells - tile_cells && cell < snn::tensor_cells;
                const bool expected = singleton[w] && (pulse == Pulse::tensor_to_cuda ?
                    (cell < tile_cells || (ticks == 2 && (group0 || last_tile))) :
                    (group0 || (ticks == 2 && cell < lane_count)));
                if (observed[i] != unsigned(expected)) {
                    std::fprintf(stderr, "pulse=%c ticks=%u warp=%zu cell=%d expected=%d GPU=%u\n",
                                 pulse == Pulse::tensor_to_cuda ? 'A' : 'B',
                                 ticks, w, cell, int(expected), observed[i]);
                    return 4;
                }
                count += observed[i];
            }
            std::printf("pulse=%c ticks=%u singletons=%u verified_cells=%zu spikes=%zu pass\n",
                        pulse == Pulse::tensor_to_cuda ? 'A' : 'B', ticks, singletons,
                        total_cells, count);
        }
    }
    return 0;
}
} // namespace

int main() { return check_singletons(); }
