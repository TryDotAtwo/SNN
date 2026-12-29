#include "full_backward.cuh"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include <cuda_runtime.h>

namespace full_shd {
namespace {

using namespace shd::full;

constexpr int tile_count = warps * tiles_per_warp;
constexpr int matrix_rows = 16;
constexpr int matrix_columns = 8;
constexpr int weights_per_tile = matrix_rows * matrix_rows;
constexpr int time_tile = 8;
#ifdef SHD_FLOW
#include "causal_credit.cuh"
#endif

constexpr int logical_tile(int cell) {
    return cell / cells_per_warp * tiles_per_warp + cell % cells_per_warp / tile_cells;
}

// Inverse of shd::full::tensor_cell_offset for the C register fragment.
__device__ int row_of(int cell) { return (cell % lanes) / 4 + 8 * (cell / pair_cells); }
__device__ int column_of(int cell) { return 2 * (cell & 3) + (cell / lanes & 1); }

__device__ float rounded_weight(const float* weights, int index) {
    return __half2float(__float2half_rn(weights[index]));
}

__device__ void accumulate_partial(float* partials, int module, float contribution, float inv_scale, int slot) {
    for (int offset = lanes / 2; offset; offset /= 2)
        contribution += __shfl_down_sync(0xffffffffu, contribution, offset);
    if ((threadIdx.x & (lanes - 1)) == 0)
        partials[module * threshold_partial_warps + slot] += contribution * inv_scale;
}

template<bool AdaptiveThreshold, bool AdaptiveLeak, bool Regional, bool Local = false>
__device__ half surrogate_delta(float raw, float cutoff, float retention, float own_next_delta,
                               float spike_error, const half* previous, int cell,
                               float* threshold_partials, float* leak_partials, int module, float inv_scale,
                               half reset_mix, const float* initial_voltage, int partial_slot = -1) {
#ifdef SHD_HIDDEN_RING
    if (cutoff == 32768.f) return __float2half_rn(0.f);
#endif
    const int slot = partial_slot < 0 ? int(threadIdx.x) / lanes : partial_slot;
    const float distance = 1.0f + 5.0f * fabsf(raw - cutoff);
    const float spike_adjoint = spike_error / (distance * distance);
    const bool fired = raw >= cutoff;
    const float reset_carry = Regional && fired ? retention * own_next_delta * __half2float(reset_mix) : 0.f;
    const float membrane = fired ? reset_carry : retention * own_next_delta;
    const float d_voltage = membrane + spike_adjoint;
    if constexpr (AdaptiveThreshold) {
        // The firing decision in the membrane reset is detached. A learned
        // reset retains the difference between the voltage and the threshold.
        if constexpr (Local)
            *threshold_partials += -spike_adjoint - reset_carry;
        else if (threshold_partials)
            accumulate_partial(threshold_partials, module, -spike_adjoint - reset_carry, inv_scale, slot);
    }
    if constexpr (AdaptiveLeak) {
        if (leak_partials && (previous || initial_voltage)) {
            float previous_voltage;
            if (previous) {
                const half previous_raw = previous[cell];
                previous_voltage = Regional
                    ? __half2float(reset_voltage(previous_raw, __float2half_rn(cutoff), reset_mix))
                    : (__half2float(previous_raw) >= cutoff ? 0.f : __half2float(previous_raw));
            } else {
                previous_voltage = initial_voltage[cell];
            }
#ifdef SHD_LATCH_LEVEL
            // d(lambda*v + (1-lambda)*target) / d(lambda).
            if (previous_voltage >= .5f * SHD_LATCH_LEVEL)
                previous_voltage -= SHD_LATCH_LEVEL;
#endif
            if constexpr (Local) *leak_partials += d_voltage * previous_voltage;
            else accumulate_partial(leak_partials, module, d_voltage * previous_voltage, inv_scale, slot);
        }
    }
    return __float2half_rn(d_voltage);
}

template<bool AdaptiveThreshold, bool AdaptiveLeak, bool Regional = false>
__global__ void backward_tick(BackwardLayout layout, const half* raw, const float* region_error,
                              const float* weights, const half* previous, const half* later, half* delta, float scale,
                              Thresholds thresholds, float* threshold_partials, Leaks leaks, float* leak_partials,
                              RegionalAdjoints regional, int t) {
    __shared__ float outgoing_delta[matrix_columns][matrix_rows];
    __shared__ float outgoing_weights[matrix_rows][matrix_rows];
    const int tile = blockIdx.x;
    const int cell = threadIdx.x;
    const int row = row_of(cell);
    const int col = column_of(cell);
    const TensorTile source = layout.tensors[tile];
    const TensorTargets target = layout.targets[tile];
    const int tensor_cell = source.first_cell + cell;
    const int tensor_roi = layout.neuron_roi[tensor_cell];
    int local_pair=tile%tiles_per_warp < pairs_per_warp
        ? tile/tiles_per_warp*pairs_per_warp+tile%tiles_per_warp : -1;
#ifdef SHD_FLOW
    if(regional.active){
        const int frames=t;
        t=regional.active[tensor_roi];
        if(t<0)return;
        auto r=regional.regions[tensor_roi];
        int relative=tile-r.first_tile;
        local_pair=relative<r.pairs?r.first_pair+relative:-1;
        const size_t off=size_t(t)*neurons;
        raw+=off;delta+=off;
        previous=t&&leak_partials?raw-neurons:nullptr;
        later=t+1<frames?delta+neurons:nullptr;
        region_error+=off;
    }
#endif
#ifdef SHD_CELL_IO
    float tensor_error = region_error[tensor_cell] * scale;
#else
    float tensor_error = region_error[tensor_roi] * scale;
#endif

    if (later) {
        const TensorTile dest = layout.tensors[target.tensor];
        outgoing_delta[col][row] = __half2float(later[dest.first_cell + cell]);
        outgoing_weights[cell / matrix_rows][cell % matrix_rows] =
            rounded_weight(weights, dest.first_weight + cell);
        outgoing_weights[cell / matrix_rows + 8][cell % matrix_rows] =
            rounded_weight(weights, dest.first_weight + cell + tile_cells);
        __syncthreads();

        // The previous export C[r,c] serves as source B[(r/8)*8+c,r%8].
        const int k = (row / 8) * 8 + col;
        #pragma unroll
        for (int j = 0; j < matrix_rows; ++j) {
            tensor_error = fmaf(outgoing_delta[row % 8][j], outgoing_weights[j][k], tensor_error);
        }
        const int fragment = cell / pair_cells;
        const int element = cell % pair_cells;
        #pragma unroll
        for (int tap = 0; tap < 2; ++tap) {
            const int out_id = target.cuda[fragment][tap];
            if (out_id >= 0) {
                const CudaPair pair = layout.pairs[out_id];
                const int weight = pair.first_weight + element + (element / lanes + tap) * lanes;
                tensor_error = fmaf(__half2float(later[pair.first_cell + element]),
                                    rounded_weight(weights, weight), tensor_error);
            }
        }
    }

    float tensor_membrane = later ? __half2float(later[tensor_cell]) : 0.0f;
    const int tensor_module = (AdaptiveThreshold || AdaptiveLeak) ? threshold_module(tensor_cell) : 0;
    const float tensor_cutoff = AdaptiveThreshold ? threshold_float(thresholds, tensor_module) : threshold;
    const float tensor_leak = AdaptiveLeak ? leak_float(leaks, tensor_module) : leak;
    const half tensor_reset = __float2half_rn(Regional ? regional.dynamics.reset_mix[tensor_roi] : 0.f);
    const float* initial_voltage = Regional && t == 0 ? regional.initial.voltage : nullptr;
    delta[tensor_cell] = surrogate_delta<AdaptiveThreshold, AdaptiveLeak, Regional>(__half2float(raw[tensor_cell]),
        tensor_cutoff, tensor_leak, tensor_membrane, tensor_error, previous, tensor_cell,
        threshold_partials, leak_partials, tensor_module, 1.f / scale, tensor_reset, initial_voltage);

    if (local_pair>=0 && cell < pair_cells) {
        const int pair_id = local_pair;
        const CudaPair pair = layout.pairs[pair_id];
        const int cuda_cell = pair.first_cell + cell;
        const int cuda_roi = layout.neuron_roi[cuda_cell];
#ifdef SHD_CELL_IO
        float cuda_error = region_error[cuda_cell] * scale;
#else
        float cuda_error = region_error[cuda_roi] * scale;
#endif
        float cuda_membrane = 0.0f;
        if (later) {
            cuda_membrane = __half2float(later[cuda_cell]);
            cuda_error = fmaf(__half2float(later[pair.input_cell[0] + cell]),
                              rounded_weight(weights, pair.first_return + cell), cuda_error);
        }
        const int cuda_module = (AdaptiveThreshold || AdaptiveLeak) ? threshold_module(cuda_cell) : 0;
        const float cuda_cutoff = AdaptiveThreshold ? threshold_float(thresholds, cuda_module) : threshold;
        const float cuda_leak = AdaptiveLeak ? leak_float(leaks, cuda_module) : leak;
        if constexpr (Regional) {
            const int portal_lane = cuda_cell - regional.regions[cuda_roi].portal_cell;
            if (unsigned(portal_lane) < portal_lanes) {
                if (regional.remote) cuda_error += scale * regional.remote[t * regions_count + cuda_roi];
                if (later
#if defined(SHD_HOLD_ON_SILENCE) && SHD_HOLD_ON_SILENCE
                    && regional.tape.portal_count[(t + 1) * regions_count + cuda_roi] != 0
#endif
                ) {
                    const half decay = __float2half_rn(regional.dynamics.adapt_decay[cuda_roi]);
                    const float one_minus_decay = __half2float(__hsub(__float2half_rn(1.f), decay));
                    cuda_error += regional.activity[(t + 1) * regions_count + cuda_roi] *
                                  (one_minus_decay / float(portal_lanes));
                }
            }
        }
        const half cuda_reset = __float2half_rn(Regional ? regional.dynamics.reset_mix[cuda_roi] : 0.f);
        delta[cuda_cell] = surrogate_delta<AdaptiveThreshold, AdaptiveLeak, Regional>(__half2float(raw[cuda_cell]),
            cuda_cutoff, cuda_leak, cuda_membrane, cuda_error, previous, cuda_cell,
            threshold_partials, leak_partials, cuda_module, 1.f / scale, cuda_reset, initial_voltage);
    }
}

__device__ float warp_sum(float x) {
    for (int step = lanes / 2; step; step /= 2) x += __shfl_down_sync(0xffffffffu, x, step);
    return x;
}

__device__ __forceinline__ float finish_region_tick(RegionalAdjoints regional, int roi, int t,
                                                    float inverse_scale, float current, float reset,
                                                    float next_activity) {
    const int index = t * regions_count + roi;
    const float lambda = __half2float(__float2half_rn(regional.dynamics.adapt_decay[roi]));
    const float k = __half2float(__float2half_rn(regional.dynamics.adapt_strength[roi]));
    // The next update owns the Jacobian from this state to the next.
    float propagation = lambda;
#if defined(SHD_HOLD_ON_SILENCE) && SHD_HOLD_ON_SILENCE
    if (next_activity != 0.f && regional.tape.portal_count[index + regions_count] == 0)
        propagation = 1.f;
#endif
    const float carry = fmaf(propagation, next_activity, -k * current);
    regional.current[index] = current;
    regional.activity[index] = carry;
    if (regional.gradient) {
        const float a = __half2float(regional.tape.adaptation[index]);
        const float previous = t ? __half2float(regional.tape.adaptation[index - regions_count])
            : (regional.initial.activity ? __half2float(regional.initial.activity[roi]) : 0.f);
        const float drive = __half2float(__float2half_rn(float(regional.tape.portal_count[index]) / float(portal_lanes)));
        regional.gradient[roi] += reset * inverse_scale;
        regional.gradient[regions_count + roi] -= current * a * inverse_scale;
#if defined(SHD_HOLD_ON_SILENCE) && SHD_HOLD_ON_SILENCE
        if (regional.tape.portal_count[index] != 0)
#endif
            regional.gradient[2 * regions_count + roi] += carry * (previous - drive) * inverse_scale;
        regional.gradient[3 * regions_count + roi] += current * __half2float(regional.tape.incoming[index]) * inverse_scale;
    }
    return carry;
}

__global__ void backward_region_tick(BackwardLayout layout, RegionalAdjoints regional, const half* raw,
                                     const half* delta, const half* next_delta, int t, float inverse_scale,
                                     Thresholds thresholds, Leaks leaks) {
    constexpr int block_threads = 128;
    __shared__ float current_sums[block_threads / lanes], reset_sums[block_threads / lanes];
    const int roi = blockIdx.x;
#ifdef SHD_FLOW
    if(regional.active){
        int frames=t;
        t=regional.active[roi];
        if(t<0)return;
        raw+=size_t(t)*neurons;delta+=size_t(t)*neurons;
        next_delta=t+1<frames?delta+neurons:nullptr;
    }
#endif
    const Region region = regional.regions[roi];
    const int first_tensor_cell = layout.tensors[region.first_tile].first_cell;
    const int tensor_size = region.tiles * tile_cells;
    const int first_cuda_cell = layout.pairs[region.first_pair].first_cell;
    float current = 0.f, reset = 0.f;
    for (int i = threadIdx.x; i < region.cells; i += block_threads) {
        const int cell = i < tensor_size ? first_tensor_cell + i : first_cuda_cell + i - tensor_size;
        current += __half2float(delta[cell]);
        if (next_delta && regional.gradient) {
            const int module = threshold_module(cell);
            const float v = __half2float(raw[cell]);
            const float theta = threshold_float(thresholds, module);
            if (v >= theta) {
                const float above_threshold = __half2float(__hsub(raw[cell], threshold_half(thresholds, module)));
                reset += leak_float(leaks, module) * __half2float(next_delta[cell]) * above_threshold;
            }
        }
    }
    current = warp_sum(current);
    reset = warp_sum(reset);
    if ((threadIdx.x & (lanes - 1)) == 0) {
        current_sums[threadIdx.x / lanes] = current;
        reset_sums[threadIdx.x / lanes] = reset;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    current = 0.f;
    reset = 0.f;
    for (int w = 0; w < block_threads / lanes; ++w) {
        current += current_sums[w];
        reset += reset_sums[w];
    }
    const int index = t * regions_count + roi;
    finish_region_tick(regional, roi, t, inverse_scale, current, reset,
                       next_delta ? regional.activity[index + regions_count] : 0.f);
}

#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
#include "cube_backward.cuh"
#endif

template<bool Adaptive>
__global__ void gradient_non_tensor(BackwardLayout layout, const half* raw, const half* delta,
                                    float* gradient, int ticks, float inv_scale, Thresholds thresholds,
                                    const std::uint32_t* initial_spikes) {
    const int tile = blockIdx.x;
    const int cell = threadIdx.x;
    const TensorTile tensor = layout.tensors[tile];
    float bias = 0.0f;
    for (int t = 0; t < ticks; ++t) {
        bias += __half2float(delta[size_t(t) * neurons + tensor.first_cell + cell]);
    }
    gradient[tensor.first_bias + cell] += bias * inv_scale;

    const int tile_in_warp = tile % tiles_per_warp;
    if (tile_in_warp < pairs_per_warp && cell < pair_cells) {
        const int pair_id = tile / tiles_per_warp * pairs_per_warp + tile_in_warp;
        const CudaPair pair = layout.pairs[pair_id];
        const float cutoff0 = Adaptive ? threshold_float(thresholds, threshold_module(pair.input_cell[0])) : threshold;
        const float cutoff1 = Adaptive ? threshold_float(thresholds, threshold_module(pair.input_cell[1])) : threshold;
        const float cutoff_return = Adaptive ? threshold_float(thresholds, threshold_module(pair.first_cell + cell)) : threshold;
        float cuda_bias = __half2float(delta[pair.first_cell + cell]);
        float weight0 = 0.0f, weight1 = 0.0f, return_weight = 0.0f;
        if (initial_spikes) {
            weight0 = initial_spikes[pair.input_cell[0] + cell] ? cuda_bias : 0.f;
            weight1 = initial_spikes[pair.input_cell[1] + cell] ? cuda_bias : 0.f;
            if (initial_spikes[pair.first_cell + cell])
                return_weight = __half2float(delta[pair.input_cell[0] + cell]);
        }
        for (int t = 1; t < ticks; ++t) {
            const half* source = raw + size_t(t - 1) * neurons;
            const half* dst = delta + size_t(t) * neurons;
            const float cuda_delta = __half2float(dst[pair.first_cell + cell]);
            cuda_bias += cuda_delta;
            weight0 += __half2float(source[pair.input_cell[0] + cell]) >= cutoff0 ? cuda_delta : 0.0f;
            weight1 += __half2float(source[pair.input_cell[1] + cell]) >= cutoff1 ? cuda_delta : 0.0f;
            if (__half2float(source[pair.first_cell + cell]) >= cutoff_return) {
                return_weight += __half2float(dst[pair.input_cell[0] + cell]);
            }
        }
        const int first_input_weight = pair.first_weight + cell + cell / lanes * lanes;
        gradient[first_input_weight] += weight0 * inv_scale;
        gradient[first_input_weight + lanes] += weight1 * inv_scale;
        gradient[pair.first_bias + cell] += cuda_bias * inv_scale;
        gradient[pair.first_return + cell] += return_weight * inv_scale;
    }
}

template<bool Adaptive>
__global__ void gradient_tensor(const TensorTile* tiles, const half* raw, const half* delta,
                                float* gradient, int ticks, float inv_scale, Thresholds thresholds,
                                const std::uint32_t* initial_spikes) {
    // Load one tile's spikes and adjoints once, then sum the eight columns that
    // share each native Tensor weight. The outer time tile amortizes barriers.
    __shared__ float out[time_tile][matrix_columns][matrix_rows];
    __shared__ float in[time_tile][matrix_columns][matrix_rows];
    const TensorTile tile = tiles[blockIdx.x];
    const float cutoff = Adaptive ? threshold_float(thresholds, threshold_module(tile.source_cell)) : threshold;
    const int w = threadIdx.x;
    const int r = w / matrix_rows;
    const int k = w % matrix_rows;
    const int cell = w % tile_cells;
    const int cell_row = row_of(cell);
    const int cell_col = column_of(cell);
    float sum = 0.0f;
    for (int start = initial_spikes ? 0 : 1; start < ticks; start += time_tile) {
        const int active = min(time_tile, ticks - start);
        for (int dt = w / tile_cells; dt < active; dt += 2) {
            const int tick = start + dt;
            out[dt][cell_col][cell_row] = __half2float(delta[size_t(tick) * neurons + tile.first_cell + cell]);
            const bool spike = tick == 0 ? initial_spikes[tile.source_cell + cell] != 0
                : __half2float(raw[size_t(tick - 1) * neurons + tile.source_cell + cell]) >= cutoff;
            in[dt][cell_row % 8][cell_row / 8 * 8 + cell_col] = spike ? 1.0f : 0.0f;
        }
        __syncthreads();
        for (int dt = 0; dt < active; ++dt) {
            #pragma unroll
            for (int column = 0; column < matrix_columns; ++column) {
                sum = fmaf(out[dt][column][r], in[dt][column][k], sum);
            }
        }
        __syncthreads();
    }
    gradient[tile.first_weight + w] += sum * inv_scale;
}

__global__ void reduce_per_module(float* partials, float* gradient) {
    const int module = blockIdx.x * blockDim.x + threadIdx.x;
    if (module >= threshold_modules) return;
    float sum = 0.f;
    for (int i = 0; i < threshold_partial_warps; ++i) {
        const int index = module * threshold_partial_warps + i;
        sum += partials[index];
        partials[index] = 0.f;
    }
    gradient[module] = sum;
}

__global__ void reduce_shared(float* partials, float* gradient) {
    __shared__ float per_thread[256];
    const int tid = threadIdx.x;
    float sum = 0.f;
    for (int i = tid; i < threshold_partials_count; i += blockDim.x) {
        sum += partials[i];
        partials[i] = 0.f;
    }
    per_thread[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (tid < step) per_thread[tid] += per_thread[tid + step];
        __syncthreads();
    }
    if (tid == 0) gradient[0] = per_thread[0];
}

template<bool AdaptiveThreshold, bool AdaptiveLeak>
cudaError_t launch_backward(const BackwardLayout& layout, const half* voltage,
                            const float* regional_error, const float* weights, half* delta,
                            float* gradient, int ticks, float loss_scale, cudaStream_t stream,
                            Thresholds thresholds, float* threshold_partials, Leaks leaks, float* leak_partials) {
    for (int t = ticks - 1; t >= 0; --t) {
        const size_t offset = size_t(t) * neurons;
        backward_tick<AdaptiveThreshold, AdaptiveLeak><<<tile_count, tile_cells, 0, stream>>>(
            layout, voltage + offset, regional_error + size_t(t) * regions_count, weights,
            AdaptiveLeak && leak_partials && t > 0 ? voltage + offset - neurons : nullptr,
            t + 1 < ticks ? delta + offset + neurons : nullptr, delta + offset, loss_scale,
            thresholds, threshold_partials, leaks, leak_partials, {}, t);
    }
    const float inv_scale = 1.0f / loss_scale;
    gradient_non_tensor<AdaptiveThreshold><<<tile_count, tile_cells, 0, stream>>>(
        layout, voltage, delta, gradient, ticks, inv_scale, thresholds, nullptr);
    gradient_tensor<AdaptiveThreshold><<<tile_count, weights_per_tile, 0, stream>>>(
        layout.tensors, voltage, delta, gradient, ticks, inv_scale, thresholds, nullptr);
    return cudaGetLastError();
}

cudaError_t reduce_partials(float* partials, float* gradient, int count, cudaStream_t stream) {
    if (!partials || !gradient) return cudaErrorInvalidValue;
    constexpr int threads = 256;
    if (count == 1)
        reduce_shared<<<1, threads, 0, stream>>>(partials, gradient);
    else if (count == threshold_modules)
        reduce_per_module<<<(threshold_modules + threads - 1) / threads, threads, 0, stream>>>(partials, gradient);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

}  // namespace

TensorTargetList backward_targets(const shd::full::Graph& graph) {
    TensorTargetList targets{};
    for (auto& target : targets) target = {-1, {{-1, -1}, {-1, -1}}};
    for (int dst = 0; dst < tile_count; ++dst) {
        int src = logical_tile(graph.tensors[dst].source_cell);
        if (src < 0 || src >= tile_count || targets[src].tensor >= 0) {
            throw std::invalid_argument("Tensor recurrence must give one outgoing tile per source tile");
        }
        targets[src].tensor = dst;
    }
    for (int dst = 0; dst < static_cast<int>(graph.cuda_pairs.size()); ++dst) {
        for (int tap = 0; tap < 2; ++tap) {
            const int cell = graph.cuda_pairs[dst].input_cell[tap];
            const int src = logical_tile(cell);
            const int fragment = cell % tile_cells / pair_cells;
            if (cell < 0 || cell % pair_cells || src >= tile_count || targets[src].cuda[fragment][tap] >= 0) {
                throw std::invalid_argument("Invalid outgoing CUDA tap in production graph");
            }
            targets[src].cuda[fragment][tap] = dst;
        }
    }
    return targets;
}

cudaError_t backward(const BackwardLayout& layout, const half* voltage,
                     const float* regional_error, const float* weights, half* delta,
                     float* accumulated_gradient, int ticks, float loss_scale, cudaStream_t stream,
                     Thresholds thresholds, float* threshold_partials, Leaks leaks, float* leak_partials) {
    if (!layout.tensors || !layout.pairs || !layout.neuron_roi || !layout.targets ||
        !voltage || !regional_error || !weights || !delta || !accumulated_gradient ||
        ticks <= 0 || !std::isfinite(loss_scale) || loss_scale <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    if (thresholds.mode != ThresholdMode::Fixed && (!thresholds.master || threshold_count(thresholds.mode) == 0))
        return cudaErrorInvalidValue;
    if (leaks.mode != LeakMode::Fixed && (!leaks.master || leak_count(leaks.mode) == 0))
        return cudaErrorInvalidValue;
    const auto fixed_leak = leaks.mode == LeakMode::Fixed;
    const auto fixed_threshold = thresholds.mode == ThresholdMode::Fixed;
    const auto launch = fixed_threshold
        ? (fixed_leak ? launch_backward<false, false> : launch_backward<false, true>)
        : (fixed_leak ? launch_backward<true, false> : launch_backward<true, true>);
    return launch(layout, voltage, regional_error, weights, delta, accumulated_gradient, ticks, loss_scale,
                  stream, thresholds, threshold_partials, leaks, leak_partials);
}

cudaError_t reduce_threshold_gradients(float* partials, float* gradient, ThresholdMode mode, cudaStream_t stream) {
    return reduce_partials(partials, gradient, threshold_count(mode), stream);
}

cudaError_t reduce_leak_gradients(float* partials, float* gradient, LeakMode mode, cudaStream_t stream) {
    return reduce_partials(partials, gradient, leak_count(mode), stream);
}

cudaError_t backward_regional(const BackwardLayout& layout, const half* voltage,
                              const float* regional_error, const float* weights, half* delta,
                              float* gradient, int ticks, float loss_scale, Thresholds thresholds,
                              float* threshold_partials, Leaks leaks, float* leak_partials,
                              RegionalAdjoints regional, cudaStream_t stream) {
    if (thresholds.mode != ThresholdMode::PerModule || leaks.mode != LeakMode::PerModule ||
        !thresholds.master || !leaks.master || !regional.regions || !regional.current || !regional.activity ||
        !regional.tape.adaptation || !regional.tape.incoming || !regional.tape.portal_count || !voltage || !delta ||
        !regional_error || !weights || ticks <= 0 || !std::isfinite(loss_scale) || loss_scale <= 0.f)
        return cudaErrorInvalidValue;
    const float inv_scale = 1.f / loss_scale;
    const auto run = [&](bool fused, half* out, float* grad, float* d_threshold, float* d_leak,
                         RegionalAdjoints view) -> cudaError_t {
#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
        static const bool mma_enabled = [] {
            const char* flag = std::getenv("CUBE_MMA_GRAD");
            return !flag || std::strcmp(flag, "1") == 0;
        }();
        static thread_local CubeGradProfile profile;
        const bool timing = profile.enabled && profile.done < profile.samples &&
                            fused && grad && grad == gradient;
        if (timing) {
            const auto status = profile.mark(0, stream);
            if (status != cudaSuccess) return status;
        }
        if (fused) {
            if (view.gradient || d_threshold || d_leak)
                cube_backward<true><<<regions_count, cube_threads, 0, stream>>>(layout, voltage, regional_error,
                    weights, out, loss_scale, thresholds, d_threshold, leaks, d_leak, view, ticks);
            else
                cube_backward<false><<<regions_count, cube_threads, 0, stream>>>(layout, voltage, regional_error,
                    weights, out, loss_scale, thresholds, nullptr, leaks, nullptr, view, ticks);
        } else
#endif
        {
#ifdef SHD_FLOW
            if(view.active){
                static_assert(sizeof(int)==4);
                auto status=cudaMemsetAsync(view.pending,0,sizeof(int)*ticks*regions_count,stream);
                if(status!=cudaSuccess)return status;
                status=cudaMemsetAsync(view.credit,0,sizeof(float)*ticks*regions_count,stream);
                if(status!=cudaSuccess)return status;
                build_dependencies<<<dim3(regions_count,ticks),32,0,stream>>>(view,ticks);
                const float boost=std::getenv("REMOTE_X4")?4.f:1.f;
                int left=ticks*regions_count;
                for(int wave=1;left;wave++){
                    ready_regions<<<(regions_count+127)/128,128,0,stream>>>(view);
                    backward_tick<true,true,true><<<tile_count,tile_cells,0,stream>>>(layout,voltage,
                        regional_error,weights,nullptr,nullptr,out,loss_scale,thresholds,d_threshold,leaks,d_leak,view,ticks);
                    backward_region_tick<<<regions_count,128,0,stream>>>(layout,view,voltage,out,nullptr,ticks,inv_scale,thresholds,leaks);
                    release_sources<<<regions_count,32,0,stream>>>(view,ticks,inv_scale*boost);
                    if(wave>=ticks && (wave-ticks)%8==0){
                        int next;
                        status=cudaMemcpyAsync(&next,view.remaining,sizeof(next),cudaMemcpyDeviceToHost,stream);
                        if(status!=cudaSuccess)return status;
                        status=cudaStreamSynchronize(stream);
                        if(status!=cudaSuccess)return status;
                        if(next>=left||next<0)return cudaErrorInvalidValue;
                        left=next;
                    }
                }
            }else
#endif
            for (int t = ticks - 1; t >= 0; --t) {
                const size_t offset = size_t(t) * neurons;
                const half* later = t + 1 < ticks ? out + offset + neurons : nullptr;
                backward_tick<true, true, true><<<tile_count, tile_cells, 0, stream>>>(
#ifdef SHD_CELL_IO
                    layout, voltage + offset, regional_error + offset, weights,
#else
                    layout, voltage + offset, regional_error + size_t(t) * regions_count, weights,
#endif
                    t && d_leak ? voltage + offset - neurons : nullptr, later, out + offset, loss_scale,
                    thresholds, d_threshold, leaks, d_leak, view, t);
                backward_region_tick<<<regions_count, 128, 0, stream>>>(
                    layout, view, voltage + offset, out + offset, later, t, inv_scale, thresholds, leaks);
            }
        }
        if (grad) {
#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
            if (timing) {
                const auto status = profile.mark(1, stream);
                if (status != cudaSuccess) return status;
            }
#endif
            gradient_non_tensor<true><<<tile_count, tile_cells, 0, stream>>>(
                layout, voltage, out, grad, ticks, inv_scale, thresholds, view.initial.spikes);
#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
            if (timing) {
                const auto status = profile.mark(2, stream);
                if (status != cudaSuccess) return status;
            }
            if (fused && mma_enabled && !view.initial.spikes) {
                cube_gradient_tensor<<<tile_count / cube_grad_warps, cube_grad_warps * lanes, 0, stream>>>(
                    layout.tensors, voltage, out, grad, inv_scale, thresholds, ticks);
            } else
#endif
            {
                gradient_tensor<true><<<tile_count, weights_per_tile, 0, stream>>>(
                    layout.tensors, voltage, out, grad, ticks, inv_scale, thresholds, view.initial.spikes);
            }
#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
            if (timing) {
                const auto status = profile.mark(3, stream);
                if (status != cudaSuccess) return status;
            }
#endif
        }
        return cudaGetLastError();
    };
    bool fast = false;
#if defined(SHD_CUBE_FAST_BACKWARD) && SHD_CUBE_FAST_BACKWARD
    static const bool use_cube_backward = [] {
        const char* mode = std::getenv("SHD_CUBE_FAST_BACKWARD");
        return !mode || mode[0] != '0';
    }();
    fast = use_cube_backward && ticks <= cube_max_steps && ticks % cube_steps == 0;
    static const bool compare = [] {
        const char* mode = std::getenv("CUBE_COMPARE_GRAD");
        return mode && std::strcmp(mode, "1") == 0;
    }();
    if (fast && compare) {
        static std::atomic<unsigned> checks{0};
        const unsigned pass = checks.fetch_add(1, std::memory_order_relaxed);
        if (pass < 2)
            return compare_cube_pass(run, pass + 1, ticks, delta, gradient, threshold_partials, leak_partials, regional, stream);
    }
#endif
    return run(fast, delta, gradient, threshold_partials, leak_partials, regional);
}

}  // namespace full_shd
