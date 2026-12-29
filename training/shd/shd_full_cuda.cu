#include "shd_cuda.hpp"
#include "event_census.cuh"
#include "beam_cuda.hpp"
#include "full_backward.cuh"
#include "full_forward.cuh"
#include "full_inference.cuh"
#include "full_lattice.cuh"
#include "full_transport.cuh"
#include "cube_shift.cuh"
#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
#if !SHD_CUBE_INDEXED_CARRY || !defined(SHD_CUBE_EVENT_CELLS) || !SHD_CUBE_EVENT_CELLS
#error SHD_CUBE_HALF_SLAB requires packed event inference
#endif
#include "cube_half_slab.cuh"
#endif

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
namespace shape = shd::full;

constexpr int threads = 128;
constexpr int ticks = 100;
constexpr int bands = 140;
#ifdef SHD_AUDITORY_PAIR_STREAM
constexpr bool auditory_pair_stream = true;
static_assert(SHD_AUDITORY_PAIR_STREAM == 1 && ticks % 2 == 0);
#else
constexpr bool auditory_pair_stream = false;
#endif
#ifndef SNN_OUTPUT_CLASSES
#define SNN_OUTPUT_CLASSES 20
#endif
constexpr int classes = SNN_OUTPUT_CLASSES;
constexpr int readout_bins = ticks / full_shd::inference_bin_ticks;
constexpr int readout_width = readout_bins * shape::regions_count;
constexpr int signed_readout_width = 2 * readout_width;
static_assert(ticks / readout_bins == full_shd::inference_bin_ticks);
constexpr int readout_parameters = (readout_width + 1) * classes;
constexpr int parameters = shape::parameters + readout_parameters;
constexpr float readout_gain = 8.f;
constexpr float input_gain = 0.22f;
constexpr float loss_scale = 1024.f;
constexpr int region_parameters = 4 * shape::regions_count;
constexpr int quant_families = 3;
constexpr int quant_parameters = shape::warps * quant_families;
constexpr float quant_init = 1.f / 256.f;
constexpr float quant_levels = 127.f;
constexpr float quant_min = 1.f / 4096.f;
constexpr float quant_max = 1.f / 32.f;
constexpr int report_interval = 512;
constexpr int stream_backprop_clips = 4;
constexpr int beam_size = 8;
constexpr int beam_moves = 3;
constexpr int beam_adjoint_skip_update = 2;
constexpr float beam_distance_scale = 16.f;
constexpr int beam_bands = beam_size * beam_size;
constexpr int beam_default_ticks = readout_bins;
constexpr int spike_probe_ticks = 100;
constexpr int spike_probe_width = spike_probe_ticks * shape::neurons;
constexpr int spike_probe_max_regularizers = 8;
constexpr int spike_probe_score_tile = 256 * threads;
constexpr int spike_probe_score_blocks = (spike_probe_width + spike_probe_score_tile - 1) / spike_probe_score_tile;
// pool_spikes uses one grid Y index per child. Grid X uses signed regional indices.
constexpr uint32_t beam_sequence_max_children = 65535;
constexpr uint32_t beam_sequence_max_ticks =
    (std::numeric_limits<int>::max() - threads + 1) / shape::regions_count;
static_assert(beam_bands <= bands && beam_moves <= classes);
thread_local std::string last_error;

enum class Mode { Random, Readout, Full };
enum class BeamWeights : uint32_t { Native, FloatLattice, FloatMaster };

struct ModelSpec {
    Mode mode;
    full_shd::ThresholdMode thresholds = full_shd::ThresholdMode::Fixed;
    full_shd::ThresholdAccess access = full_shd::ThresholdAccess::Fixed;
    full_shd::LeakMode leaks = full_shd::LeakMode::Fixed;
    full_shd::LeakAccess leak_access = full_shd::LeakAccess::Fixed;
    bool freeze_thresholds = false;
    bool regional = false;
    bool continuous = false;
    bool lattice = false;
};

ModelSpec parse_mode(const char* name) {
    using full_shd::LeakAccess;
    using full_shd::LeakMode;
    using full_shd::ThresholdAccess;
    using full_shd::ThresholdMode;
    const std::string model = name ? name : "";
    if (auditory_pair_stream && model == "full-adaptive")
        throw std::invalid_argument("packed auditory input requires continuous adaptive inference");
    if (model == "full") return {Mode::Full};
    if (model == "full-readout") return {Mode::Readout};
    if (model == "full-random") return {Mode::Random};
    if (model == "full-adaptive" || model == "full-adaptive-stream")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::PerModule, LeakAccess::Constant, false, true, model == "full-adaptive-stream"};
    if (model == "full-adaptive-stream-lattice")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::PerModule, LeakAccess::Constant, false, true, true, true};
    if (model == "full-threshold-shared") return {Mode::Full, ThresholdMode::Shared, ThresholdAccess::Uniform};
    if (model == "full-threshold-module-constant")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant};
    if (model == "full-threshold-module" || model == "full-threshold-module-registers")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Registers};
    if (model == "full-leak-fixed")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::Fixed, LeakAccess::Fixed, true};
    if (model == "full-leak-shared")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::Shared, LeakAccess::Uniform, true};
    if (model == "full-leak-module" || model == "full-leak-module-constant")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::PerModule, LeakAccess::Constant, true};
    if (model == "full-leak-module-registers")
        return {Mode::Full, ThresholdMode::PerModule, ThresholdAccess::Constant,
                LeakMode::PerModule, LeakAccess::Registers, true};
    throw std::invalid_argument("expected a full SHD model");
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
}

#define CUDA_CHECK(call) check((call), #call)
#define BLAS_CHECK(call) check_blas((call), #call)

constexpr int grid(int count) { return (count + threads - 1) / threads; }

#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
// Use the same lane permutation as fast_warp::load_rows and the same
// round-to-nearest conversions as the native prologue. No new quantization.
__global__ void cube_pack_half_slab(const float* weights, cube_half_slab::Warp* packed) {
    static_assert(shape::slab_stride == 6144 && shape::tiles_per_warp == 12);
    const unsigned lane = threadIdx.x, warp = blockIdx.x;
    const float* src = weights + warp * shape::slab_stride;
    auto& dst = packed[warp];
    const auto pair = [&](int lo, int stride) {
        const unsigned low = __half_as_ushort(__float2half_rn(src[lo]));
        const unsigned high = __half_as_ushort(__float2half_rn(src[lo+stride]));
        return low | (high << 16);
    };
    for (int m=0; m<12; ++m) {
        const int a = m*256 + 16*(lane/4) + 2*(lane%4);
        dst.rows[m][lane] = make_uint4(pair(a,1), pair(a+128,1), pair(a+8,1), pair(a+136,1));
        const int b = shape::tensor_bias_offset + 128*m + lane;
        dst.bias[m][lane] = make_uint2(pair(b,32), pair(b+64,32));
    }
    for (int g=0; g<6; ++g) {
        const int e = shape::cuda_weight_offset + 128*g + lane;
        dst.edges[g][lane] = make_uint2(pair(e,64), pair(e+32,64));
        const int b = 64*g + lane;
        dst.bias_return[g][lane] = make_uint2(pair(shape::cuda_bias_offset+b,32),
                                               pair(shape::cuda_return_offset+b,32));
    }
}
#endif

template<class T> class Device {
public:
    explicit Device(std::size_t count = 0) { resize(count); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (data_) cudaFree(data_); }

    void resize(std::size_t count) {
        if (count <= capacity_) return;
        T* next = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&next), count * sizeof(T)));
        std::swap(next, data_);
        capacity_ = count;
        if (next) CUDA_CHECK(cudaFree(next));
    }
    void upload(const T* values, std::size_t count) {
        resize(count);
        CUDA_CHECK(cudaMemcpy(data_, values, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* values, std::size_t count) const {
        CUDA_CHECK(cudaMemcpy(values, data_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() { CUDA_CHECK(cudaMemsetAsync(data_, 0, capacity_ * sizeof(T))); }
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};

class Blas {
public:
    Blas() { BLAS_CHECK(cublasCreate(&handle_)); }
    ~Blas() { cublasDestroy(handle_); }
    cublasHandle_t get() const { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
};

class Event {
public:
    ~Event() { if (handle_) cudaEventDestroy(handle_); }
    cudaEvent_t get() {
        if (!handle_) CUDA_CHECK(cudaEventCreate(&handle_));
        return handle_;
    }
private:
    cudaEvent_t handle_ = nullptr;
};

// pure-eval makes one warmup call, then scores one 25-tick window per parent.
// No CUDA events or extra synchronization unless CUBE_PROFILE is enabled.
class CubeProfile {
public:
    CubeProfile() {
        const char* flag = std::getenv("CUBE_PROFILE");
        enabled_ = flag && *flag && std::strcmp(flag, "0") != 0;
    }
    bool begin() {
        if (!enabled_) return false;
        if (!warmed_) {
            for (auto& event : events_) event.get();
            warmed_ = true;
            return false;
        }
        mark(0);
        return true;
    }
    void mark(unsigned i) { CUDA_CHECK(cudaEventRecord(events_[i].get())); }
    void finish() {
        mark(5);
        CUDA_CHECK(cudaEventSynchronize(events_[5].get()));
        for (unsigned i = 0; i < 5; ++i) {
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, events_[i].get(), events_[i+1].get()));
            us_[i] += 1000. * ms;
        }
        if (++count_ == 200) {
            enabled_ = false;
            std::fprintf(stderr, "cube_profile n=%u ticks=25 warmup=1 mean_us h2d_clear=%.3f "
                "setup_current=%.3f native_forward_with_mailbox_clear=%.3f pooling=%.3f d2h=%.3f\n",
                count_, us_[0]/count_, us_[1]/count_, us_[2]/count_, us_[3]/count_, us_[4]/count_);
        }
    }
private:
    Event events_[6];
    double us_[5]{};
    unsigned count_ = 0;
    bool enabled_ = false, warmed_ = false;
};

struct Dataset {
    Device<uint8_t> frames, labels;
    uint32_t samples = 0;
};

struct Totals {
    double loss;
    unsigned correct;
    unsigned tape_errors;
};

__device__ half band_current(const uint8_t* frames, uint32_t sample, int tick, int band, const float* gains) {
    const auto count = frames[(std::size_t(sample) * ticks + tick) * bands + band];
    return __float2half_rn((gains ? gains[band] : input_gain) * log1pf(float(count)));
}

// Exactly one auditory input band drives each selected area.
__device__ half frame_current(const uint8_t* frames, uint32_t sample, int tick, int roi, const float* gains) {
    const int band = (roi * bands + shape::regions_count - 1) / shape::regions_count;
    return band < bands && band * shape::regions_count / bands == roi
        ? band_current(frames, sample, tick, band, gains) : __float2half_rn(0.f);
}

__global__ void make_current(const uint8_t* frames, uint32_t sample, const float* gains, half* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ticks * shape::regions_count)
        output[i] = frame_current(frames, sample, i / shape::regions_count, i % shape::regions_count, gains);
}

__global__ void make_stream_current(const uint8_t* frames, const uint32_t* order, int clips,
                                    const float* gains, half* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int time = i / shape::regions_count;
    if (time < clips * ticks)
        output[i] = frame_current(frames, order[time / ticks], time % ticks, i % shape::regions_count, gains);
}

__global__ void make_stream_auditory_pairs(const uint8_t* frames, const uint32_t* order, int clips,
                                           const float* gains, half2* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int time = 2 * (i / bands);
    if (time < clips * ticks) {
        const int band = i % bands;
        const uint32_t sample = order[time / ticks];
        const int tick = time % ticks;
        output[i] = __halves2half2(band_current(frames, sample, tick, band, gains),
                                  band_current(frames, sample, tick + 1, band, gains));
    }
}

__device__ float sum_warp(float value) {
    for (int step = 16; step; step /= 2) value += __shfl_down_sync(0xffffffffu, value, step);
    return value;
}

__device__ float sum_block(float value, float* partials) {
    const int lane = threadIdx.x & 31;
    value = sum_warp(value);
    if (!lane) partials[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) return sum_warp(lane < threads / 32 ? partials[lane] : 0.f);
    return 0.f;
}

__global__ void input_gradient(const uint8_t* frames, uint32_t sample, const float* current, float* gradient) {
    __shared__ float partials[threads / 32];
    const int band = blockIdx.x;
    const int roi = band * shape::regions_count / bands;
    float sum = 0.f;
    for (int t = threadIdx.x; t < ticks; t += blockDim.x) {
        const auto count = frames[(size_t(sample) * ticks + t) * bands + band];
        sum += current[t * shape::regions_count + roi] * log1pf(float(count));
    }
    sum = sum_block(sum, partials);
    if (!threadIdx.x) gradient[band] += sum / loss_scale;
}

__device__ bool beam_event_present(const uint8_t* state, int band) {
    return state[band / beam_size] == band % beam_size;
}

constexpr int beam_parent_pulse_window = 100;
constexpr int beam_parent_pulse_interval = 10;
constexpr std::array<unsigned, 5> hybrid_boundaries{0, 10, 25, 50, 100};
constexpr int hybrid_features = (hybrid_boundaries.size() - 1) * shape::regions_count;
constexpr float max_half_current = 65504.f;
#ifndef SNN_FRONTIER_SLOTS
#define SNN_FRONTIER_SLOTS 24
#endif
#ifndef SNN_FRONTIER_WINDOW_TICKS
#define SNN_FRONTIER_WINDOW_TICKS 100
#endif
constexpr int frontier_slots = SNN_FRONTIER_SLOTS;
constexpr int frontier_window_ticks = SNN_FRONTIER_WINDOW_TICKS;
constexpr int frontier_bins = frontier_window_ticks / full_shd::inference_bin_ticks;
constexpr int frontier_features = frontier_bins * shape::regions_count;
constexpr int frontier_slot_regions = shape::regions_count / frontier_slots;
constexpr int frontier_head_params = 1 + frontier_bins * frontier_slot_regions;
constexpr float beam_parent_stream_readout_step = 1.f / 32.f;
constexpr int board_head_bins = 3;
constexpr int board_head_width = board_head_bins * shape::regions_count;
constexpr int board_head_weights = board_head_width * beam_bands;
constexpr int board_head_parameters = board_head_weights + beam_bands;
constexpr int beam_family_size = beam_moves + 1;
constexpr int joint_board_channels = beam_family_size * beam_bands;
constexpr int joint_board_weights = readout_width * joint_board_channels;
constexpr int joint_board_parameters = joint_board_weights + joint_board_channels;
constexpr float joint_board_weight = 0.25f;
constexpr int residual_hidden = 32;
constexpr int residual_first_weights = board_head_width * residual_hidden;
constexpr int residual_parameters = residual_first_weights + 2 * residual_hidden;
constexpr int beam_projection_count = beam_bands * shape::regions_count;
constexpr float beam_projection_bound = 2.f;
static_assert(beam_parent_pulse_window % beam_parent_pulse_interval == 0);
static_assert(frontier_slots == 16 || frontier_slots == 24);
static_assert(frontier_window_ticks == 50 || frontier_window_ticks == beam_parent_pulse_window);
static_assert(frontier_window_ticks % full_shd::inference_bin_ticks == 0);
static_assert(frontier_bins <= readout_bins);
static_assert(board_head_bins <= readout_bins);
static_assert(beam_family_size <= classes);

struct BoardTotals {
    double loss;
    unsigned tokens_correct;
    unsigned boards_correct;
};

__global__ void board_reconstruction_loss(const uint8_t* state, const float* logits,
                                          const float* biases, float* error, BoardTotals* totals) {
    __shared__ float position_losses[beam_size];
    __shared__ unsigned position_correct[beam_size];
    const int position = threadIdx.x;
    const int first = position * beam_size;
    const int label = state[position];
    float values[beam_size];
    int predicted = 0;
    #pragma unroll
    for (int token = 0; token < beam_size; ++token) {
        values[token] = logits[first + token] + biases[first + token];
        if (values[token] > values[predicted]) predicted = token;
    }
    const float best = values[predicted];
    float sum = 0.f;
    #pragma unroll
    for (int token = 0; token < beam_size; ++token) sum += expf(values[token] - best);
    position_losses[position] = (best - values[label] + logf(sum)) / beam_size;
    position_correct[position] = predicted == label;
    if (error) {
        #pragma unroll
        for (int token = 0; token < beam_size; ++token)
            error[first + token] = (expf(values[token] - best) / sum - float(token == label)) / beam_size;
    }
    __syncthreads();
    if (!position) {
        unsigned correct = 0;
        for (int i = 0; i < beam_size; ++i) {
            totals->loss += position_losses[i];
            correct += position_correct[i];
        }
        totals->tokens_correct += correct;
        totals->boards_correct += correct == beam_size;
    }
}

__global__ void reconstruct_beam_family(const float* logits, const float* biases,
                                       const uint8_t* boards, uint8_t* decoded,
                                       float* error, double* loss) {
    const int board = blockIdx.x;
    const int position = threadIdx.x;
    const int first = board * beam_bands + position * beam_size;
    const int bias = first % joint_board_channels;
    float values[beam_size];
    int predicted = 0;
    #pragma unroll
    for (int token = 0; token < beam_size; ++token) {
        values[token] = logits[first + token] + biases[bias + token];
        if (values[token] > values[predicted]) predicted = token;
    }
    if (decoded) decoded[board * beam_size + position] = uint8_t(predicted);
    if (!boards) return;
    if (boards[board * beam_size] == UINT8_MAX) {
        if (error) {
            #pragma unroll
            for (int token = 0; token < beam_size; ++token) error[first + token] = 0.f;
        }
        return;
    }
    const int label = boards[board * beam_size + position];
    const float best = values[predicted];
    float sum = 0.f;
    #pragma unroll
    for (int token = 0; token < beam_size; ++token) sum += expf(values[token] - best);
    constexpr float scale = 1.f / (beam_size * beam_family_size);
    atomicAdd(loss, double((best - values[label] + logf(sum)) * scale));
    if (error) {
        #pragma unroll
        for (int token = 0; token < beam_size; ++token)
            error[first + token] = (expf(values[token] - best) / sum - float(token == label)) * scale;
    }
}

__global__ void joint_board_bias_gradient(const float* error, int parents, float* gradient) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= joint_board_channels) return;
    float sum = 0.f;
    for (int p = 0; p < parents; ++p) sum += error[p * joint_board_channels + channel];
    gradient[channel] += joint_board_weight * sum;
}

template<bool Add>
__global__ void early_regional_adjoint(const float* feature_adjoint, const shape::Region* regions, float* result) {
    constexpr int bin_ticks = beam_parent_pulse_window / readout_bins;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (Add ? board_head_width : readout_width)) return;
    const int roi = i % shape::regions_count;
    const int tick0 = i / shape::regions_count * bin_ticks;
    const float adjoint = i < board_head_width
        ? feature_adjoint[i] * readout_gain / float(regions[roi].cells * bin_ticks) : 0.f;
    for (int tick = tick0; tick < tick0 + bin_ticks; ++tick) {
        float& value = result[tick * shape::regions_count + roi];
        if constexpr (Add) value += adjoint;
        else value = adjoint;
    }
}

__global__ void add_parent_residual(float* hidden, const float* biases, const float* output_weights, float* logits) {
    const int i = threadIdx.x;
    const float activation = fmaxf(0.f, hidden[i] + biases[i]);
    hidden[i] = activation;
    const float residual = sum_warp(activation * output_weights[i]);
    if (i == 0 && residual != 0.f) logits[0] += residual;
}

__global__ void parent_residual_adjoint(const float* hidden, const float* output_weights, const float* error,
                                        float* hidden_adjoint, float* bias_gradient, float* output_gradient) {
    const int i = threadIdx.x;
    const float activation = hidden[i];
    const float delta = activation > 0.f ? error[0] * output_weights[i] : 0.f;
    hidden_adjoint[i] = delta;
    bias_gradient[i] += delta;
    output_gradient[i] += error[0] * activation;
}

template<int Count>
__global__ void update_dense_head(float* weights, const float* gradient, float* moment, float* variance,
                                  float inv_batch, float lr, float correction1, float correction2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Count) return;
    const float g = gradient[i] * inv_batch;
    const float m = moment[i] = 0.9f * moment[i] + 0.1f * g;
    const float v = variance[i] = 0.999f * variance[i] + 0.001f * g * g;
    weights[i] -= lr * correction1 * m / (sqrtf(v * correction2) + 1.e-8f);
}

__global__ void make_parent_projection(const uint8_t* states, const float* weights, int parents, half* drive) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= parents * shape::regions_count) return;
    const uint8_t* state = states + (index / shape::regions_count) * beam_size;
    const int roi = index % shape::regions_count;
    float sum = 0.f;
    #pragma unroll
    for (int position = 0; position < beam_size; ++position) {
        const int event = position * beam_size + state[position];
        sum += weights[event * shape::regions_count + roi];
    }
    drive[index] = __float2half_rn(sum);
}

__global__ void make_frontier_projection(const uint8_t* states, const float* weights, int slots, half* drive) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= shape::regions_count) return;
    const int slot = roi / frontier_slot_regions;
    float sum = 0.f;
    if (slot < slots) {
        const uint8_t* state = states + slot * beam_size;
        #pragma unroll
        for (int position = 0; position < beam_size; ++position) {
            const int event = position * beam_size + state[position];
            sum += weights[event * shape::regions_count + roi];
        }
    }
    drive[roi] = __float2half_rn(sum);
}

template<bool NativeCounts, bool SlotHeads = false>
__global__ void score_frontier(const uint32_t* counts, const float* features,
                               const shape::Region* regions, const float* head, float* scores) {
    const int slot = blockIdx.x;
    if constexpr (SlotHeads) head += slot * frontier_head_params;
    __shared__ float partials[threads / 32];
    float sum = 0.f;
    for (int feature = threadIdx.x; feature < frontier_head_params - 1; feature += blockDim.x) {
        const int bin = feature / frontier_slot_regions;
        const int roi = slot * frontier_slot_regions + feature % frontier_slot_regions;
        const int i = bin * shape::regions_count + roi;
        float normalized;
        if constexpr (NativeCounts) {
            normalized = readout_gain * float(counts[i])
                / float(regions[roi].cells * full_shd::inference_bin_ticks);
        } else {
            normalized = features[i];
        }
        sum = fmaf(head[feature + 1], normalized, sum);
    }
    sum = sum_block(sum, partials);
    if (!threadIdx.x) scores[slot] = head[0] + sum;
}

__global__ void score_signed_parents(const uint32_t* counts, const shape::Region* regions,
                                     const float* head, float* scores) {
    const int board = blockIdx.x;
    const uint32_t* row = counts + size_t(board) * readout_width;
    const float* weights = head + 1;
    __shared__ float partials[threads / 32];
    float sum = 0.f;
    for (int i = threadIdx.x; i < readout_width; i += blockDim.x) {
        const int low = int(row[i] & 0xffffu);
        const int high = int(row[i] >> 16);
        const int roi = i % shape::regions_count;
        const float cells = float(regions[roi].cells * full_shd::inference_bin_ticks);
        const float total = readout_gain * float(low + high) / cells;
        const float difference = readout_gain * float(low - high) / cells;
        sum = fmaf(weights[i], total, sum);
        sum = fmaf(weights[readout_width + i], difference, sum);
    }
    sum = sum_block(sum, partials);
    if (!threadIdx.x) scores[board] = head[0] + sum;
}

__global__ void frontier_regional_adjoint(const float* scores, const float* targets, int slots,
                                          const float* head, const shape::Region* regions, float* result) {
    constexpr int bin_ticks = full_shd::inference_bin_ticks;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_features) return;
    const int roi = i % shape::regions_count;
    const int slot = roi / frontier_slot_regions;
    const int bin = i / shape::regions_count;
    float adjoint = 0.f;
    if (slot < slots && targets[slot] >= 0.f) {
        // Loss is half the squared distance error in native units (moves / 16).
        const float residual = (scores[slot] - targets[slot]) / (beam_distance_scale * beam_distance_scale);
        const int feature = bin * frontier_slot_regions + roi % frontier_slot_regions;
        adjoint = residual * head[feature + 1] * readout_gain / float(regions[roi].cells * bin_ticks);
    }
    for (int tick = bin * bin_ticks; tick < (bin + 1) * bin_ticks; ++tick)
        result[tick * shape::regions_count + roi] = adjoint;
}

template<int WindowTicks>
__global__ void stamp_parent_projection(const half* drive, int parents, half* external) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int tick = index / shape::regions_count;
    if (tick >= parents * WindowTicks) return;
    const int parent = tick / WindowTicks;
    external[index] = tick % beam_parent_pulse_interval == 0
        ? drive[parent * shape::regions_count + index % shape::regions_count] : __float2half_rn(0.f);
}

__global__ void parent_projection_gradient(const uint8_t* states, int parents, const float* current, float* gradient) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= shape::regions_count) return;
    // Each ROI thread owns one column across all board events, including repeated events.
    for (int parent = 0; parent < parents; ++parent) {
        const uint8_t* state = states + parent * beam_size;
        const int start = parent * beam_parent_pulse_window;
        float sum = 0.f;
        for (int tick = start; tick < start + beam_parent_pulse_window; tick += beam_parent_pulse_interval)
            sum += current[tick * shape::regions_count + roi];
        const float grad = sum / loss_scale;
        #pragma unroll
        for (int position = 0; position < beam_size; ++position) {
            const int event = position * beam_size + state[position];
            gradient[event * shape::regions_count + roi] += grad;
        }
    }
}

__global__ void frontier_projection_gradient(const uint8_t* states, int slots, const float* current, float* gradient) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = roi / frontier_slot_regions;
    if (roi >= shape::regions_count || slot >= slots) return;
    const uint8_t* state = states + slot * beam_size;
    float sum = 0.f;
    for (int tick = 0; tick < frontier_window_ticks; tick += beam_parent_pulse_interval)
        sum += current[tick * shape::regions_count + roi];
    const float grad = sum / loss_scale;
    #pragma unroll
    for (int position = 0; position < beam_size; ++position) {
        const int event = position * beam_size + state[position];
        gradient[event * shape::regions_count + roi] += grad;
    }
}

// One state passed in launch parameters. The projection and head banks
// live on device for all parents. No CPU intermediate or extra resident warp.
struct CubeBoard { uint8_t color[48]; };
struct CubeLayer { CubeBoard board[8]; };
constexpr int cube_features = 2 * shape::regions_count;
constexpr int cube_outputs = 19;
__device__ __forceinline__ void stamp_cube(const CubeBoard& board, const float* weights, half* external) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int n = shape::regions_count;
    if (roi >= n) return;
    float x = weights[288*n + roi];
    #pragma unroll
    for (int i = 0; i < 48; ++i)
        x += weights[(i*6 + board.color[i])*n + roi];
    const half h = __float2half_rn(x);
    // Non-impulse frames are cleared once when binding the checkpoint.
    #pragma unroll
    for (int t = 0; t < 25; t += beam_parent_pulse_interval)
        external[t*n + cube_shift::destination(roi, t)] = h;
}
__global__ void cube_input(CubeBoard board, const float* weights, half* external) {
    stamp_cube(board, weights, external);
}
__global__ void cube_layer(const __grid_constant__ CubeLayer layer, const float* weights, half* external) {
    stamp_cube(layer.board[blockIdx.y], weights, external + blockIdx.y * 25 * shape::regions_count);
}
#ifdef SHD_CUBE_COUNTS
__global__ void cube_layer_buffer(const CubeBoard* boards, const float* weights, half* external) {
    stamp_cube(boards[blockIdx.y], weights, external + blockIdx.y * 25 * shape::regions_count);
}

// One owner and one outstanding CPU call. The eight graphs reuse the same
// staging buffers. A rebind can move native banks, so discard captures.
struct CubeGraphs {
    cudaGraphExec_t exec[8]{};
    cudaStream_t stream{};
    CubeBoard* host_in = nullptr;
    float* host_out = nullptr;
    Device<CubeBoard> boards;
    void clear() {
        for(auto& g:exec) if(g) { cudaGraphExecDestroy(g); g=nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream=nullptr; }
        if (host_in) { cudaFreeHost(host_in); host_in=nullptr; }
        if (host_out) { cudaFreeHost(host_out); host_out=nullptr; }
    }
    ~CubeGraphs() { clear(); }
    void bind() {
        clear();
        const char* enabled=std::getenv("CUBE_GRAPH");
        if(!enabled || std::strcmp(enabled,"1")) return;
        boards.resize(8);
        CUDA_CHECK(cudaMallocHost(&host_in,8*sizeof(CubeBoard)));
        CUDA_CHECK(cudaMallocHost(&host_out,8*cube_outputs*sizeof(float)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
};
#endif
__global__ void cube_head(const float* weights, const float* features,
                          const shape::Region* regions, const unsigned* counts, float* outputs,
                          unsigned horizon=full_shd::cube_prefix) {
    const int a = blockIdx.x;
    counts += blockIdx.y*cube_features;
    outputs += blockIdx.y*cube_outputs;
    float x = 0;
#if defined(SHD_CUBE_COUNTS) && defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    const int terms = horizon <= 10 ? shape::regions_count : cube_features;
#else
    constexpr int terms = cube_features;
#endif
    for (int i = threadIdx.x; i < terms; i += blockDim.x) {
#if defined(SHD_CUBE_COUNTS)
        constexpr int n = shape::regions_count;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
        const unsigned length = i < n ? (horizon < 10 ? horizon : 10u) : horizon-10u;
        const float f = readout_gain * float(counts[i]) / float(regions[i % n].cells * length);
#else
        const float f = readout_gain * float(counts[i])
            / float(regions[i % n].cells * (i < n ? 10u : full_shd::cube_prefix - 10u));
#endif
#else
        const float f = features[i];
#endif
        x = fmaf(weights[a*cube_features+i], f-1.6f, x);
    }
    __shared__ float partial[threads/32];
    const int lane = threadIdx.x & 31;
    for (int d=16; d; d/=2) x += __shfl_down_sync(0xffffffffu,x,d);
    if (!lane) partial[threadIdx.x/32] = x;
    __syncthreads();
    if (!threadIdx.x) {
        float y = weights[cube_outputs*cube_features + a];
        for (int i=0;i<threads/32;++i) y += partial[i];
        outputs[a] = y;
    }
}

__global__ void make_hybrid_current(const float* drive, int origin, int frames, half* external) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frames * shape::regions_count) return;
    const int tick = origin + i / shape::regions_count;
    external[i] = __float2half_rn(tick % beam_parent_pulse_interval == 0
        ? drive[cube_shift::source(i % shape::regions_count, tick)] : 0.f);
}

__global__ void hybrid_regional_adjoint(const float* pooled_adjoint, const shape::Region* regions,
                                       int frames, float* regional_error) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= shape::regions_count) return;
    const float value = pooled_adjoint[roi] * readout_gain / float(regions[roi].cells * frames);
    for (int tick = 0; tick < frames; ++tick)
        regional_error[tick * shape::regions_count + roi] = value;
}

__global__ void hybrid_drive_adjoint(const float* current, int frames, float* result) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    if (roi >= shape::regions_count) return;
    float sum = 0.f;
    for (int tick = 0; tick < frames; tick += beam_parent_pulse_interval)
        sum += current[tick * shape::regions_count + cube_shift::destination(roi, tick)];
    result[roi] = sum / loss_scale;
}

__global__ void update_parent_projection(float* weights, float* gradient, float* moment, float* variance,
                                        float inv_batch, float lr, float correction1, float correction2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= beam_projection_count) return;
    const float g = fminf(1.f, fmaxf(-1.f, gradient[i] * inv_batch));
    const float m = moment[i] = 0.9f * moment[i] + 0.1f * g;
    const float v = variance[i] = 0.999f * variance[i] + 0.001f * g * g;
    const float step = 3.f * lr * correction1 * m / (sqrtf(v * correction2) + 1.e-8f);
    weights[i] = fminf(beam_projection_bound, fmaxf(-beam_projection_bound, weights[i] - step));
}

template<bool IsolatedParent>
__global__ void beam_current(const uint8_t* states, int parents, int window_ticks,
                             const float* gains, half* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int time = i / shape::regions_count;
    if (time >= parents * window_ticks) return;
    if constexpr (IsolatedParent) {
        if (time % beam_parent_pulse_interval != 0) {
            output[i] = __float2half_rn(0.f);
            return;
        }
    }
    const int roi = i % shape::regions_count;
    const int band = (roi * bands + shape::regions_count - 1) / shape::regions_count;
    const int parent = time / window_ticks;
    const bool present = band < beam_bands && band * shape::regions_count / bands == roi
        && beam_event_present(states + parent * beam_size, band);
    output[i] = __float2half_rn(present ? gains[band] : 0.f);
}

template<bool IsolatedParent>
__global__ void beam_input_gradient(const uint8_t* states, int parents, int window_ticks,
                                    const float* current, float* gradient) {
    const int band = threadIdx.x;
    const int roi = band * shape::regions_count / bands;
    float sum = 0.f;
    for (int parent = 0; parent < parents; ++parent) {
        if (!beam_event_present(states + parent * beam_size, band)) continue;
        constexpr int step = IsolatedParent ? beam_parent_pulse_interval : 1;
        for (int t = parent * window_ticks; t < (parent + 1) * window_ticks; t += step)
            sum += current[t * shape::regions_count + roi];
    }
    gradient[band] += sum / loss_scale;
}

__device__ int quant_family(int local) {
    if (local < shape::tensor_bias_offset) return 0;
    if (local >= shape::cuda_return_offset) return 2;
    return local >= shape::cuda_weight_offset && local < shape::cuda_bias_offset ? 1 : -1;
}

__global__ void quantize_native(const float* master, const float* scales, float* effective) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= shape::parameters) return;
    const int local = index % shape::slab_stride;
    const int family = quant_family(local);
    float value = master[index];
    if (family >= 0) {
        const float step = scales[index / shape::slab_stride * quant_families + family];
        value = step * nearbyintf(fmaxf(-quant_levels, fminf(quant_levels, value / step)));
    }
    effective[index] = __half2float(__float2half_rn(value));
}

__global__ void quantize_lattice_native(const float* master, float* effective) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= shape::parameters) return;
    const int limit = full_shd::lattice_slot_bound(index % shape::slab_stride);
    const float value = master[index];
    const float units = fmaxf(-float(limit), fminf(float(limit), value * full_shd::lattice_denominator));
    int level = __float2int_rn(units);
    if (limit == full_shd::lattice_synapse_units && level == 0)
        level = value < 0.f ? -1 : 1;
    effective[index] = level * full_shd::lattice_step;
}

__global__ void quant_step_gradient(const float* master, const float* scales, float* weights, float* destination) {
    __shared__ float partials[threads / 32];
    const int number = blockIdx.x;
    const int base = (number / quant_families) * shape::slab_stride;
    const int family = number % quant_families;
    const int begin = family == 0 ? 0 : family == 1 ? shape::cuda_weight_offset : shape::cuda_return_offset;
    const int end = family == 0 ? shape::tensor_bias_offset : family == 1 ? shape::cuda_bias_offset : shape::slab_stride;
    const float step = scales[number];
    float sum = 0.f;
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float value = master[base + i] / step;
        const float clipped = fmaxf(-quant_levels, fminf(quant_levels, value));
        const bool interior = value == clipped;
        sum += weights[base + i] * (nearbyintf(clipped) - (interior ? value : 0.f));
        if (!interior) weights[base + i] = 0.f;
    }
    sum = sum_block(sum, partials);
    if (!threadIdx.x) destination[number] = sum * rsqrtf(float(end - begin) * quant_levels);
}

template<bool AdaptiveThreshold, int FixedBinTicks = ticks / readout_bins>
__global__ void pool_spikes(const half* tape, const shape::Region* regions, float* readout_features,
                            full_shd::Thresholds thresholds, int window_bin_ticks) {
    const int bin_ticks = FixedBinTicks == 0 ? window_bin_ticks : FixedBinTicks;
    const int roi = blockIdx.x % shape::regions_count;
    const int bin = blockIdx.x / shape::regions_count;
    const shape::Region region = regions[roi];
    const int tensor_count = region.tiles * shape::tile_cells;
    const int tensor_base = region.warp * shape::cells_per_warp
        + (region.first_tile % shape::tiles_per_warp) * shape::tile_cells;
    const int cuda_base = region.warp * shape::cells_per_warp + shape::tensor_cells
        + (region.first_pair % shape::pairs_per_warp) * shape::pair_cells;
    const int window = blockIdx.y;
    const int begin = window * readout_bins * bin_ticks + bin * bin_ticks;
    unsigned total = 0;
    for (int t = begin; t < begin + bin_ticks; ++t) {
        const half* frame = tape + std::size_t(t) * shape::neurons;
        for (int n = threadIdx.x; n < tensor_count; n += blockDim.x) {
            const int cell = tensor_base + n;
            const float cutoff = AdaptiveThreshold ? full_shd::threshold_float(thresholds, full_shd::threshold_module(cell))
                                                   : shape::threshold;
            total += __half2float(frame[cell]) >= cutoff;
        }
        for (int n = threadIdx.x; n < region.cells - tensor_count; n += blockDim.x) {
            const int cell = cuda_base + n;
            const float cutoff = AdaptiveThreshold ? full_shd::threshold_float(thresholds, full_shd::threshold_module(cell))
                                                   : shape::threshold;
            total += __half2float(frame[cell]) >= cutoff;
        }
    }
    __shared__ unsigned warp_count[threads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const unsigned reduced = __reduce_add_sync(0xffffffffu, total);
    if (lane == 0) warp_count[warp] = reduced;
    __syncthreads();
    if (threadIdx.x == 0) {
        total = 0;
        for (int w = 0; w < threads / 32; ++w) total += warp_count[w];
        readout_features[window * readout_width + blockIdx.x] = readout_gain * float(total) / float(region.cells * bin_ticks);
    }
}

__global__ void accumulate_spike_probe(const half* tape, full_shd::Thresholds thresholds,
                                       const float* targets, const uint8_t* keep, int groups,
                                       float* covariance, uint32_t* mixed_count) {
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= spike_probe_width) return;
    const half cutoff = full_shd::threshold_half(thresholds,
        full_shd::threshold_module(feature % shape::neurons));
    float xy = 0.f;
    uint32_t mixed = 0;
    for (int g = 0; g < groups; ++g) {
        if (keep && !keep[g]) continue;
        const half* window = tape + size_t(g) * beam_moves * spike_probe_width + feature;
        const bool a = __hge(window[0], cutoff);
        const bool b = __hge(window[spike_probe_width], cutoff);
        const bool c = __hge(window[2 * spike_probe_width], cutoff);
        const int count = int(a) + int(b) + int(c);
        if (count == 0 || count == beam_moves) continue;
        // A mixed binary triple always has centered sum of squares 2/3.
        ++mixed;
        xy += (a ? targets[beam_moves * g] : 0.f)
            + (b ? targets[beam_moves * g + 1] : 0.f)
            + (c ? targets[beam_moves * g + 2] : 0.f);
    }
    if (mixed) {
        covariance[feature] += xy;
        mixed_count[feature] += mixed;
    }
}

__global__ void score_spike_probe_tiles(const half* tape, full_shd::Thresholds thresholds,
                                        const float* covariance, const uint32_t* mixed_count,
                                        const float* penalties, int variants, float* tiles) {
    __shared__ float warp_partials[spike_probe_max_regularizers][threads / 32];
    const int start = blockIdx.x * spike_probe_score_tile;
    const int end = min(start + spike_probe_score_tile, spike_probe_width);
    const half* window = tape + size_t(blockIdx.y) * spike_probe_width;
    float sums[spike_probe_max_regularizers] = {};
    for (int feature = start + threadIdx.x; feature < end; feature += blockDim.x) {
        const half cutoff = full_shd::threshold_half(thresholds,
            full_shd::threshold_module(feature % shape::neurons));
        if (!__hge(window[feature], cutoff)) continue;
        const uint32_t mixed = mixed_count[feature];
        if (!mixed) continue;
        const float diagonal = (2.f / 3.f) * float(mixed);
        const float xy = covariance[feature];
        #pragma unroll
        for (int r = 0; r < spike_probe_max_regularizers; ++r)
            if (r < variants) sums[r] += xy / (diagonal + penalties[r]);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    for (int r = 0; r < variants; ++r) {
        const float sum = sum_warp(sums[r]);
        if (!lane) warp_partials[r][warp] = sum;
    }
    __syncthreads();
    if (!warp) {
        for (int r = 0; r < variants; ++r) {
            const float sum = sum_warp(lane < threads / 32 ? warp_partials[r][lane] : 0.f);
            if (!lane)
                tiles[(blockIdx.y * variants + r) * spike_probe_score_blocks + blockIdx.x] = sum;
        }
    }
}

__global__ void finish_spike_probe_scores(const float* tiles, float* scores) {
    __shared__ float partials[threads / 32];
    const float* tile = tiles + blockIdx.x * spike_probe_score_blocks;
    float accumulator = 0.f;
    for (int i = threadIdx.x; i < spike_probe_score_blocks; i += blockDim.x) accumulator += tile[i];
    const float score = sum_block(accumulator, partials);
    if (!threadIdx.x) scores[blockIdx.x] = score;
}

template<bool Grad>
__device__ void classify(const float* logits, const float* biases, int label, float* error,
                         double& total_loss, unsigned& correct) {
    float best = logits[0] + biases[0];
    int predicted = 0;
    for (int c = 1; c < classes; ++c) {
        const float value = logits[c] + biases[c];
        if (value > best) {
            best = value;
            predicted = c;
        }
    }
    float sum = 0;
    for (int c = 0; c < classes; ++c) {
        const float probability = expf(logits[c] + biases[c] - best);
        if constexpr (Grad) error[c] = probability;
        sum += probability;
    }
    total_loss += double(best + logf(sum) - (logits[label] + biases[label]));
    correct += predicted == label;
    if constexpr (Grad)
        for (int c = 0; c < classes; ++c) error[c] = error[c] / sum - float(c == label);
}

__global__ void loss(const float* logits, const float* biases, const uint8_t* labels,
                     uint32_t sample, float* error, Totals* totals) {
    classify<true>(logits, biases, labels[sample], error, totals->loss, totals->correct);
}

__global__ void stream_loss(const float* logits, const float* biases, const uint8_t* labels,
                            const uint32_t* order, unsigned count, Totals* totals) {
    __shared__ double losses[threads];
    __shared__ unsigned correct[threads];
    double partial_loss = 0.;
    unsigned partial_correct = 0;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        classify<false>(logits + std::size_t(i) * classes, biases, labels[order[i]], nullptr,
                        partial_loss, partial_correct);
    losses[threadIdx.x] = partial_loss;
    correct[threadIdx.x] = partial_correct;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < threads; ++i) {
            totals->loss += losses[i];
            totals->correct += correct[i];
        }
    }
}

template<class Distance>
constexpr Distance beam_masked_distance = static_cast<Distance>(-1);

template<class Distance>
__global__ void beam_loss(const float* logits, const float* biases, const Distance* distances,
                          int parents, float* error, Totals* totals) {
    for (int p = 0; p < parents; ++p) {
        const Distance* target = distances + p * beam_moves;
        int labeled = 0;
        for (int move = 0; move < beam_moves; ++move) labeled += target[move] != beam_masked_distance<Distance>;
        int selected = -1;
        int optimal = -1;
        float smallest = 0.f;
        for (int move = 0; move < beam_moves; ++move) {
            const int index = p * classes + move;
            const Distance distance = target[move];
            if (distance == beam_masked_distance<Distance>) {
                error[index] = 0.f;
                continue;
            }
            const float value = logits[index] + biases[move];
            const float residual = value - float(distance) / beam_distance_scale;
            totals->loss += 0.5 * double(residual) * residual / labeled;
            error[index] = residual / labeled;
            if (selected < 0 || value < smallest) {
                smallest = value;
                selected = move;
            }
            if (optimal < 0 || distance < target[optimal]) optimal = move;
        }
        for (int move = beam_moves; move < classes; ++move) error[p * classes + move] = 0.f;
        totals->correct += unsigned(selected >= 0 && target[selected] == target[optimal]);
    }
}

__global__ void unpack_beam_scores(const float* logits, const float* biases, int parents, float* scores) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < parents * beam_moves) {
        const int move = i % beam_moves;
        scores[i] = beam_distance_scale * (logits[i / beam_moves * classes + move] + biases[move]);
    }
}

// All prefixes see the same spike trajectory and use the first (shared scalar) head.
__global__ void beam_affine_prefixes(const float* features, const float* readout,
                                     const float* scores, float* prefixes) {
    const int prefix = int(blockIdx.x) + 1;
    if (prefix == readout_bins) {
        if (!threadIdx.x) prefixes[prefix - 1] = scores[0];
        return;
    }
    __shared__ float partials[threads / 32];
    float contribution = 0.f;
    for (int i = int(threadIdx.x); i < prefix * shape::regions_count; i += int(blockDim.x))
        contribution = fmaf(features[i], readout[i], contribution);
    const float subtotal = sum_block(contribution, partials);
    if (!threadIdx.x)
        prefixes[prefix - 1] = beam_distance_scale * (subtotal + readout[readout_width * classes]);
}

__device__ bool is_beam_goal(const uint8_t* board) {
    for (int position = 0; position < beam_size; ++position) {
        if (board[position] != position) return false;
    }
    return true;
}

constexpr int joint_rank_cutoff = 8;
constexpr float joint_rank_margin = 0.5f / beam_distance_scale;
constexpr float joint_rank_weight = 8.f;
constexpr float joint_rank_progress_weight = 8.f;
constexpr float joint_rank_edge_weight = 4.f;
constexpr float joint_rank_bellman_weight = 0.25f;

__device__ void accumulate_joint_score_pair(int good, int bad, float scale, const float* scores,
                                            float* error, Totals* totals) {
    const float gap = joint_rank_margin + (scores[good] - scores[bad]) / beam_distance_scale;
    if (gap <= 0.f) return;
    const float adjoint = scale * gap;
    totals->loss += 0.5 * double(gap) * adjoint;
    if (error) {
        error[good / beam_family_size * classes + good % beam_family_size - 1] += adjoint;
        error[bad / beam_family_size * classes + bad % beam_family_size - 1] -= adjoint;
    }
}

__device__ void accumulate_joint_frontier_rank(const float* ranking_targets, int parents,
                                               const float* scores, float* error, Totals* totals) {
    constexpr float masked = beam_masked_distance<float>;
    float lowest[joint_rank_cutoff];
    int known = 0;
    for (int slot = 0; slot < parents * beam_family_size; ++slot) {
        if (slot % beam_family_size == 0 || ranking_targets[slot] == masked) continue;
        const float target = ranking_targets[slot];
        int insert = known < joint_rank_cutoff ? known : joint_rank_cutoff - 1;
        ++known;
        if (known > joint_rank_cutoff && target >= lowest[insert]) continue;
        for (; insert > 0 && target < lowest[insert - 1]; --insert) lowest[insert] = lowest[insert - 1];
        lowest[insert] = target;
    }
    if (known <= joint_rank_cutoff) return;

    const float cutoff = lowest[joint_rank_cutoff - 1];
    int preferred = 0;
    for (int slot = 0; slot < parents * beam_family_size; ++slot) {
        if (slot % beam_family_size && ranking_targets[slot] != masked && ranking_targets[slot] <= cutoff)
            ++preferred;
    }
    if (preferred == known) return;
    // The optimizer divides all adjoints by the number of parents in the call.
    const float scale = joint_rank_weight * parents / float(preferred * (known - preferred));
    for (int good = 0; good < parents * beam_family_size; ++good) {
        const int good_head = good % beam_family_size - 1;
        if (good_head < 0 || ranking_targets[good] == masked || ranking_targets[good] > cutoff) continue;
        for (int bad = 0; bad < parents * beam_family_size; ++bad) {
            const int bad_head = bad % beam_family_size - 1;
            if (bad_head < 0 || ranking_targets[bad] <= cutoff) continue;
            accumulate_joint_score_pair(good, bad, scale, scores, error, totals);
        }
    }
}

__device__ void accumulate_joint_frontier_progress(const float* ranking_targets, int parents,
                                                   const float* scores, float* error, Totals* totals) {
    constexpr float masked = beam_masked_distance<float>;
    int best = -1;
    for (int slot = 0; slot < parents * beam_family_size; ++slot) {
        if (slot % beam_family_size == 0 || ranking_targets[slot] == masked) continue;
        if (best < 0 || ranking_targets[slot] < ranking_targets[best]
            || (ranking_targets[slot] == ranking_targets[best] && scores[slot] < scores[best]))
            best = slot;
    }
    if (best < 0) return;

    int faster_worse[joint_rank_cutoff];
    int worse = 0;
    for (int slot = 0; slot < parents * beam_family_size; ++slot) {
        if (slot % beam_family_size == 0 || ranking_targets[slot] <= ranking_targets[best]) continue;
        int insert = worse < joint_rank_cutoff ? worse : joint_rank_cutoff - 1;
        ++worse;
        if (worse > joint_rank_cutoff && scores[slot] >= scores[faster_worse[insert]]) continue;
        for (; insert > 0 && scores[slot] < scores[faster_worse[insert - 1]]; --insert)
            faster_worse[insert] = faster_worse[insert - 1];
        faster_worse[insert] = slot;
    }
    if (worse < joint_rank_cutoff) return;
    // At most seven worse candidates can outrank the best continuation when this margin holds.
    accumulate_joint_score_pair(best, faster_worse[joint_rank_cutoff - 1],
        joint_rank_progress_weight * parents, scores, error, totals);
}

template<bool Direct, bool Ranked = false, bool Progress = false>
__global__ void joint_beam_score_loss(const float* logits, const float* biases, const float* distances,
                                     const uint8_t* boards, const float* bellman_upper,
                                     const float* ranking_targets,
                                     int parents, float* scores, float* error, Totals* totals) {
    constexpr float step = 1.f / beam_distance_scale;
    constexpr float masked = beam_masked_distance<float>;
    constexpr float edge_weight = Ranked ? joint_rank_edge_weight : 1.f;
    constexpr float bellman_weight = Ranked ? joint_rank_bellman_weight : 1.f;
    for (int p = 0; p < parents; ++p) {
        float values[beam_family_size];
        float adjoints[beam_family_size]{};
        for (int slot = 0; slot < beam_family_size; ++slot) {
            // Native slots 0..2 remain the children of the previous stream format.
            const int head = slot ? slot - 1 : beam_moves;
            values[slot] = logits[p * classes + head] + biases[head];
            scores[p * beam_family_size + slot] = beam_distance_scale * values[slot];
        }
        if (!distances && (!Direct || !boards)) continue;
        const float* label = distances ? distances + p * beam_family_size : nullptr;
        const uint8_t* family = boards ? boards + p * beam_family_size * beam_size : nullptr;
        int anchors = 0;
        int edges = 0;
        int best_child = -1;
        float best_target = masked;
        for (int slot = 0; slot < beam_family_size; ++slot) {
            if (!label || label[slot] == masked) continue;
            ++anchors;
            if (slot) {
                ++edges;
                if (best_target == masked || label[slot] < best_target) best_target = label[slot];
                if (best_child < 0 || values[slot] < values[best_child]) best_child = slot;
            }
        }
        for (int slot = 0; slot < beam_family_size; ++slot) {
            if (!label || label[slot] == masked) continue;
            const float residual = values[slot] - label[slot] * step;
            adjoints[slot] = residual / anchors;
            totals->loss += 0.5 * double(residual) * adjoints[slot];
        }
        if constexpr (Direct) {
            edges = 0;
            if (family && family[0] != UINT8_MAX) {
                for (int slot = 1; slot < beam_family_size; ++slot)
                    edges += int(family[slot * beam_size] != UINT8_MAX);
            }
        } else if (label[0] == masked) {
            edges = 0;
        }
        if (edges) {
            for (int slot = 1; slot < beam_family_size; ++slot) {
                if constexpr (Direct) {
                    if (family[slot * beam_size] == UINT8_MAX) continue;
                } else if (label[slot] == masked) {
                    continue;
                }
                const float difference = values[slot] - values[0];
                const float excess = fabsf(difference) - step;
                if (excess <= 0.f) continue;
                const float adjoint = edge_weight * (copysignf(excess, difference) / edges);
                adjoints[slot] += adjoint;
                adjoints[0] -= adjoint;
                totals->loss += edge_weight * (0.5 * double(excess) * excess / edges);
            }
        }
        if constexpr (Direct) {
            if (bellman_upper && edges == beam_moves) {
                float target = 0.f;
                if (!is_beam_goal(family)) {
                    float minimum = is_beam_goal(family + beam_size) ? 0.f : values[1];
                    for (int slot = 2; slot < beam_family_size; ++slot) {
                        const float child = is_beam_goal(family + slot * beam_size) ? 0.f : values[slot];
                        minimum = fminf(minimum, child);
                    }
                    target = fmaxf(0.f, step + minimum);
                    if (bellman_upper[p] != masked) target = fminf(target, step * bellman_upper[p]);
                }
                // The Bellman target is detached; only the parent's prediction receives this adjoint.
                const float residual = values[0] - target;
                adjoints[0] += bellman_weight * residual;
                totals->loss += bellman_weight * (0.5 * double(residual) * residual);
            }
        }
        totals->correct += unsigned(best_child >= 0 && label[best_child] == best_target);
        if (error) {
            for (int head = 0; head < beam_moves; ++head) error[p * classes + head] = adjoints[head + 1];
            error[p * classes + beam_moves] = adjoints[0];
            for (int head = beam_family_size; head < classes; ++head) error[p * classes + head] = 0.f;
        }
    }
    if constexpr (Ranked) {
        if (ranking_targets) {
            accumulate_joint_frontier_rank(ranking_targets, parents, scores, error, totals);
            if constexpr (Progress) accumulate_joint_frontier_progress(ranking_targets, parents, scores, error, totals);
        }
    }
}

__global__ void grad_readout(const float* features, const float* error, float* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= readout_parameters) return;
    if (i < readout_width * classes) result[i] += error[i / readout_width] * features[i % readout_width];
    else result[i] += error[i - readout_width * classes];
}

template<int FixedBinTicks = ticks / readout_bins>
__global__ void grad_regions(const float* readout, const float* error,
                             const shape::Region* regions, float* result, int window_bin_ticks,
                             const float* feature_adjoint = nullptr) {
    const int bin_ticks = FixedBinTicks == 0 ? window_bin_ticks : FixedBinTicks;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= readout_width) return;
    float sum = feature_adjoint ? feature_adjoint[i] : 0.f;
    for (int c = 0; c < classes; ++c) sum = fmaf(error[c], readout[c * readout_width + i], sum);
    const int roi = i % shape::regions_count;
    const int tick0 = (i / shape::regions_count) * bin_ticks;
    const float adjoint = sum * readout_gain / float(regions[roi].cells * bin_ticks);
    for (int t = tick0; t < tick0 + bin_ticks; ++t) result[t * shape::regions_count + roi] = adjoint;
}

template<bool TrainLocal>
__global__ void update(float* weights, float* gradient, float* moment, float* variance,
                       uint8_t* changed, int weight_count, int leak_offset, bool freeze_thresholds, float inv_batch, float lr,
                       float correction1, float correction2, int legacy_count, bool lattice,
                       float readout_weight_scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (TrainLocal ? weight_count : readout_parameters)) return;
    const int i = TrainLocal ? index : shape::parameters + index;
    const bool threshold = TrainLocal && i >= parameters && i < leak_offset;
    if (threshold && freeze_thresholds) return;
    const bool leak_parameter = TrainLocal && i >= leak_offset && i < legacy_count;
    const bool regional = TrainLocal && weight_count > legacy_count;
    const int extra = regional ? i - legacy_count : -1;
    const bool quant_step = extra >= region_parameters + bands && extra < region_parameters + bands + quant_parameters;
    if (lattice && quant_step) return;
    const float g = fminf(1.f, fmaxf(-1.f, gradient[index] * inv_batch));
    gradient[index] = 0;
    const float m = moment[index] = 0.9f * moment[index] + 0.1f * g;
    const float v = variance[index] = 0.999f * variance[index] + 0.001f * g * g;
    const bool recurrent = TrainLocal && i < shape::parameters;
    const float base_rate = recurrent || threshold || leak_parameter ? 1.f :
        (extra >= region_parameters + bands + quant_parameters ? 8.f :
         extra >= region_parameters + bands ? 0.125f : 3.f);
    const bool linear_readout = i >= shape::parameters && i < shape::parameters + readout_width * classes;
    const float rate = linear_readout ? readout_weight_scale * base_rate : base_rate;
    const float step = rate * lr * correction1 * m / (sqrtf(v * correction2) + (recurrent ? 1.e-7f : 1.e-8f));
    float next = weights[i] - step;
    if (recurrent) {
        const int local = i % shape::slab_stride;
        const bool bias = (local >= shape::tensor_bias_offset && local < shape::cuda_weight_offset)
                       || (local >= shape::cuda_bias_offset && local < shape::cuda_return_offset);
        if (lattice) {
            const float limit = full_shd::lattice_slot_bound(local) * full_shd::lattice_step;
            next = fmaxf(-limit, fminf(limit, next));
        } else {
            next = bias ? fmaxf(-1.f, fminf(1.5f, next)) : fmaxf(-0.5f, fminf(0.5f, next));
        }
        if (!regional) next = __half2float(__float2half_rn(next));
        if (!bias && next != weights[i]) changed[i] = 1;
    }
    if (threshold) next = fminf(full_shd::max_threshold, fmaxf(full_shd::min_threshold, next));
    if (leak_parameter) next = fminf(full_shd::max_leak, fmaxf(full_shd::min_leak, next));
    if (extra >= 0) {
        if (extra < shape::regions_count) next = fminf(1.f, fmaxf(0.f, next));
        else if (extra < 2 * shape::regions_count) next = fminf(2.f, fmaxf(0.f, next));
        else if (extra < 3 * shape::regions_count) next = fminf(full_shd::max_leak, fmaxf(0.f, next));
        else if (extra < region_parameters) next = fminf(4.f, fmaxf(0.125f, next));
        else if (extra < region_parameters + bands) next = fminf(2.f, fmaxf(0.f, next));
        else if (quant_step) next = fminf(quant_max, fmaxf(quant_min, next));
        else next = fminf(8.f, fmaxf(0.25f, next));
    }
    weights[i] = next;
}

__global__ void check_tape(const half* tape, const uint32_t* spikes, Totals* totals, full_shd::Thresholds thresholds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= shape::neurons) return;
    const float pre = __half2float(tape[std::size_t(ticks - 1) * shape::neurons + i]);
    const float cutoff = full_shd::threshold_float(thresholds, full_shd::threshold_module(i));
    if (!isfinite(pre) || unsigned(pre >= cutoff) != spikes[i]) atomicAdd(&totals->tape_errors, 1);
}

#include "cube_train_profile.cuh"
#ifdef SHD_CUBE_TRAIN
#include "cube_train_io.cuh"
#include "cube_cv.cuh"
__global__ void cube_normalize_counts(const unsigned* counts, const shape::Region* regions, float* pooled) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<cube_features) {
        constexpr int n = shape::regions_count;
        pooled[i] = readout_gain * float(counts[i]) / float(regions[i%n].cells * (i<n ? 10 : 15));
    }
}

// One trajectory and the same two-column readout at each horizon. Columns
// are the observed rates before and after tick 10. Center a column that
// has no observations so it contributes neither signal nor weight gradient.
__global__ void cube_prefix_rates(const unsigned* counts, const shape::Region* regions, float* x) {
    constexpr int n = shape::regions_count;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int cells = regions[r].cells;
    const float first = readout_gain * float(counts[r]) / float(cells * 10);
    // Row order must match CubeTrainIO::project: 25, 5, 10, 15, 20 ticks.
    x[r]       = first;
    x[r + n]   = readout_gain * float(counts[r + n]) / float(cells * 15);
    x[r + 2*n] = readout_gain * float(counts[r + 2*n]) / float(cells * 5);
    x[r + 3*n] = cube_train_io::center;
    x[r + 4*n] = first;
    x[r + 5*n] = cube_train_io::center;
    x[r + 6*n] = first;
    x[r + 7*n] = readout_gain * float(counts[r + 3*n]) / float(cells * 5);
    x[r + 8*n] = first;
    x[r + 9*n] = readout_gain * float(counts[r + 4*n]) / float(cells * 10);
}

// g has already been weighted by the shared readout. Sum overlapping
// contributions *before* the sole reverse sweep, in five 5-tick bins.
__global__ void cube_prefix_adjoint(const float* g, const shape::Region* regions, float* dst) {
    constexpr int n = shape::regions_count;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int cells = regions[r].cells;
    const float first = (g[r] + g[r + 4*n] + g[r + 6*n] + g[r + 8*n])
                        * readout_gain / float(cells * 10);
    const float last = g[r + n] * readout_gain / float(cells * 15);
    const float through20 = last + g[r + 9*n] * readout_gain / float(cells * 10);
    const float bins[5] = {
        first + g[r + 2*n] * readout_gain / float(cells * 5), first,
        through20 + g[r + 7*n] * readout_gain / float(cells * 5), through20, last
    };
    #pragma unroll
    for (int t = 0; t < 25; ++t) dst[t*n + r] = bins[t/5];
}
#endif

#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
#include "cube_path.cuh"
#ifdef SHD_CUBE_TRAIN
#include "cube_path_prefix.cuh"
#endif
#endif
class FullModel {
#ifdef SHD_CHAOS
    friend struct ChaosNative;
#endif
public:
    FullModel(ModelSpec spec, int batch, uint32_t seed, int beam_ticks = 0, int beam_chunk_parents = 0,
              BeamWeights beam_weights = BeamWeights::Native)
        : mode_(spec.mode), threshold_mode_(spec.thresholds), threshold_access_(spec.access),
          leak_mode_(spec.leaks), leak_access_(spec.leak_access), freeze_thresholds_(spec.freeze_thresholds),
          regional_(spec.regional), continuous_(spec.continuous), lattice_(spec.lattice),
          leak_offset_(parameters + full_shd::threshold_count(spec.thresholds)),
          legacy_count_(leak_offset_ + full_shd::leak_count(spec.leaks)), weight_count_(legacy_count_), batch_(batch),
          beam_ticks_(beam_ticks), beam_chunk_parents_(beam_chunk_parents), beam_weights_(beam_weights),
          model_seed_(seed) {
        CUDA_CHECK(full_shd::configure_native_forward(threshold_mode_, leak_mode_, regional_, continuous_));
        if (beam_weights_ != BeamWeights::Native)
            CUDA_CHECK(full_shd::configure_native_forward_fp32(threshold_mode_, leak_mode_, regional_, continuous_));
        int tape_ticks = beam_ticks_ ? beam_ticks_ * beam_chunk_parents_ : continuous_ ? stream_backprop_clips * ticks : ticks;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH && defined(SHD_CUBE_TRAIN)
        if (beam_ticks_ == 100) tape_ticks = std::max(tape_ticks,path25::frames);
#endif
        const auto graph = shape::make_graph();
        regions_.upload(graph.regions.data(), graph.regions.size());
        std::vector<uint32_t> plan(full_shd::native_plan_words());
        if (const int status = full_shd::native_plan(plan.data(), plan.size()))
            throw std::runtime_error("native route compiler returned " + std::to_string(status));
        plan_.upload(plan.data(), plan.size());
        if (regional_) {
            auto map = full_shd::transport_map(graph, plan);
#ifdef SHD_EI
            const int percent=std::stoi(std::getenv("EI_PERCENT"));
            std::vector<unsigned> ranks;
            for(const auto &e:map.edges)
                if(!full_shd::ei_local(e.source,plan.data()+e.word/full_shd::transport_plan_stride*full_shd::transport_plan_stride))
                    ranks.push_back(full_shd::ei_rank(e.source));
            std::sort(ranks.begin(),ranks.end());
            const auto target=ranks.size()*percent/100;
            unsigned cutoff=target?ranks.at(target):0;
            const auto lo=std::lower_bound(ranks.begin(),ranks.end(),cutoff)-ranks.begin();
            const auto hi=std::upper_bound(ranks.begin(),ranks.end(),cutoff)-ranks.begin();
            if(target && target-lo>=hi-target)++cutoff;
            for(int w=0;w<shape::warps;w++){
                auto &word=plan[w*full_shd::transport_plan_stride];
                if(word>>16||cutoff>=65536)throw std::runtime_error("EI plan layout");
                word|=cutoff<<16;
            }
            plan_.upload(plan.data(),plan.size());
            printf("EI percent %d inhibitory %d edges %zu cutoff %u\n",percent,
                int(std::lower_bound(ranks.begin(),ranks.end(),cutoff)-ranks.begin()),ranks.size(),cutoff);
#endif
#ifdef SHD_MAST_TOPOLOGY
            const std::string topology=std::getenv("MAST_TOPOLOGY")?std::getenv("MAST_TOPOLOGY"):"";
            if(topology!="warp"&&topology!="block"&&topology!="weak")
                throw std::invalid_argument("expected MAST_TOPOLOGY=warp, block or weak");
            int near_count=0,far_count=0;
            for(auto &row:map.regions){
                int dst=row.begin;
                for(int i=row.begin;i<row.end;i++){
                    auto edge=map.edges[i];
                    auto &word=plan[edge.word];
                    bool far=word>>31;
                    if(topology=="warp"||(topology=="block"&&far)){
                        word&=~((edge.shift==20?1u:1023u)<<edge.shift);
                        continue;
                    }
                    (far?far_count:near_count)++;
                    map.edges[dst++]=edge;
                }
                row.end=dst;
            }
            plan_.upload(plan.data(),plan.size());
            printf("topology %s within_block %d across_blocks %d\n",topology.c_str(),near_count,far_count);
#endif
            const int regional_slots = tape_ticks * shape::regions_count;
            weight_count_ = edge_offset() + static_cast<int>(map.edges.size());
            transport_regions_.upload(map.regions.data(), map.regions.size());
            transport_edges_.upload(map.edges.data(), map.edges.size());
            observed_routes_.resize(full_shd::transport_observation_words(tape_ticks));
            published_masks_.resize(full_shd::transport_mask_words(tape_ticks));
            effective_weights_.resize(shape::parameters);
            adaptation_tape_.resize(regional_slots);
            incoming_tape_.resize(regional_slots);
            portal_count_tape_.resize(regional_slots);
            current_adjoint_.resize(regional_slots);
            activity_adjoint_.resize(regional_slots);
            portal_adjoint_.resize(regional_slots);
#ifdef SHD_FLOW
            flow_.resize(regional_slots+2*shape::regions_count+1);
#endif
        }
        if (mode_ == Mode::Full) {
            const auto targets = full_shd::backward_targets(graph);
            tiles_.upload(graph.tensors.data(), graph.tensors.size());
            pairs_.upload(graph.cuda_pairs.data(), graph.cuda_pairs.size());
            roi_.upload(graph.neuron_roi.data(), graph.neuron_roi.size());
            targets_.upload(targets.data(), targets.size());
            regional_error_.resize(tape_ticks * shape::regions_count);
            delta_.resize(std::size_t(tape_ticks) * shape::neurons);
            changed_.resize(shape::parameters);
        }
        if (mode_ != Mode::Random) {
            const int trainable = mode_ == Mode::Full ? weight_count_ : readout_parameters;
            gradient_.resize(trainable);
            moment_.resize(trainable);
            variance_.resize(trainable);
        }
        if (train_thresholds()) threshold_partials_.resize(full_shd::threshold_partials_count);
        if (adaptive_leak()) leak_partials_.resize(full_shd::threshold_partials_count);
        std::vector<float> weights(weight_count_);
        full_shd::native_initial_weights(weights.data(), seed);
        std::mt19937 rng(seed);
        std::normal_distribution<float> init(0.f, 0.1f / std::sqrt(float(readout_width)));
        for (int i = 0; i < readout_width * classes; ++i) weights[shape::parameters + i] = init(rng);
        if (beam_ticks_)
            std::fill_n(weights.begin() + shape::parameters + readout_width * classes, beam_moves, 1.f);
        std::fill(weights.begin() + parameters, weights.begin() + leak_offset_, shape::threshold);
        std::fill(weights.begin() + leak_offset_, weights.begin() + legacy_count_, shape::leak);
        if (regional_) {
            auto cursor = weights.begin() + legacy_count_;
            cursor = std::fill_n(cursor, shape::regions_count, 0.f);
            cursor = std::fill_n(cursor, shape::regions_count, 0.002f);
            cursor = std::fill_n(cursor, shape::regions_count, 0.95f);
            cursor = std::fill_n(cursor, shape::regions_count, 1.f);
            cursor = std::fill_n(cursor, bands, input_gain);
            cursor = std::fill_n(cursor, quant_parameters, lattice_ ? full_shd::lattice_step : quant_init);
            std::fill(cursor, weights.end(), 1.f);
        }
        weights_.upload(weights.data(), weights.size());
        reset_optimizer();
        std::fprintf(stderr, "native cells=%d rois=%d synaptic_weight_slots=%d local_biases=%d readout_parameters=%d thresholds=%d frozen=%d leaks=%d\n",
                     shape::neurons, shape::regions_count, shape::synaptic_weights, shape::neurons, readout_parameters,
                     leak_offset_ - parameters, int(freeze_thresholds_), legacy_count_ - leak_offset_);
        if (regional_)
            std::fprintf(stderr, "regional_params=%d input_gains=%d quant_steps=%d transport_edges=%d\n",
                         region_parameters, bands, quant_parameters, weight_count_ - edge_offset());
    }

    void upload(const uint8_t* frames, const uint8_t* labels, uint32_t count, int split) {
        if (split < 0 || split > 1 || !frames || !labels || !count) throw std::invalid_argument("invalid data upload");
        for (uint32_t i = 0; i < count; ++i)
            if (labels[i] >= classes) throw std::invalid_argument("label outside class range");
        data_[split].frames.upload(frames, std::size_t(count) * ticks * bands);
        data_[split].labels.upload(labels, count);
        data_[split].samples = count;
    }

    ShdMetrics epoch(int split, const uint32_t* indices, uint32_t count, bool training, float lr,
                     bool prediction = false) {
        if (split < 0 || split > 1 || !indices || !count || (training && (split || !(lr > 0.f) || !std::isfinite(lr))))
            throw std::invalid_argument("invalid full SHD epoch");
        if (training && mode_ == Mode::Random) throw std::invalid_argument("full-random is evaluation only");
        if (freeze_thresholds_ && !frozen_thresholds_ready_)
            throw std::invalid_argument("LEAK mode requires a frozen module-threshold checkpoint");
        last_recurrent_seconds_ = 0.;
        const full_shd::InferenceEvents inference_events = continuous_ && prediction
            ? full_shd::InferenceEvents{recurrent_begin_.get(), recurrent_end_.get()} : full_shd::InferenceEvents{};
        prediction = prediction || (regional_ && !training);
        materialize();
        if (lattice_ && prediction && split == 1) audit_lattice_weights();
        // Constant storage is a device-wide symbol. Keep it stable through the
        // synchronous result copy even if another host thread runs a different model.
        std::unique_lock<std::mutex> constant_lock(constant_mutex_, std::defer_lock);
        if (prediction && uses_constant()) constant_lock.lock();
        if (prediction) {
            prepare_inference_parameters();
        } else {
            const int tape_ticks = continuous_ ? stream_backprop_clips * ticks : ticks;
            tape_.resize(std::size_t(tape_ticks) * shape::neurons);
            final_v_.resize(shape::neurons);
            final_spikes_.resize(shape::neurons);
            if (continuous_) {
                external_.resize(tape_ticks * shape::regions_count);
                resumed_voltage_.resize(shape::neurons);
                resumed_spikes_.resize(shape::neurons);
                stream_activity_.resize(shape::regions_count);
                initial_activity_.resize(shape::regions_count);
                relay_carry_.resize(full_shd::native_forward_relay_words());
            }
        }
        const char* census = prediction && !continuous_ ? std::getenv("SNN_SPIKE_CENSUS") : nullptr;
        Device<unsigned long long> spike_total(census ? 2 : 0);
        if (census) spike_total.zero();
        const Dataset& set = data_[split];
        if (continuous_) {
            if (count > unsigned(std::numeric_limits<int>::max() - threads) / (ticks * shape::regions_count))
                throw std::invalid_argument("SHD stream is too long");
            for (uint32_t i = 0; i < count; ++i)
                if (indices[i] >= set.samples) throw std::invalid_argument("SHD index outside split");
            stream_order_.resize(count);
            if (prediction) {
                const int columns = auditory_pair_stream ? bands : shape::regions_count;
                external_.resize(std::size_t(count) * ticks * columns);
                inference_counts_.resize(std::size_t(count) * readout_width);
                features_.resize(std::size_t(count) * readout_width);
                logits_.resize(std::size_t(count) * classes);
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const bool train_local = training && mode_ == Mode::Full;
        if (train_local && (train_thresholds() || adaptive_leak())) invalidate_inference_parameters();
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        totals_.zero();
        if (training) gradient_.zero();
        if (train_local) changed_.zero();
        if (train_local && train_thresholds()) threshold_partials_.zero();
        if (train_local && adaptive_leak()) leak_partials_.zero();
        int pending = 0;
        const float* readout = weights_.get() + shape::parameters;
        float* readout_gradient = training ? gradient_.get() + (train_local ? shape::parameters : 0) : nullptr;
        if (continuous_) {
            stream_order_.upload(indices, count);
            if (prediction) infer_stream(set, count, readout, inference_events);
            else train_stream(set, indices, count, lr, layout, readout, readout_gradient, start);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = indices[i];
                if (row >= set.samples) throw std::invalid_argument("SHD index outside split");
                make_current<<<grid(ticks * shape::regions_count), threads>>>(
                    set.frames.get(), row, regional_ ? weights_.get() + input_offset() : nullptr, external_.get());
                if (prediction) {
                    CUDA_CHECK(full_shd::native_inference(native_weights(), plan_.get(), boxes_.get(), ticks,
                                                         external_.get(), inference_counts_.get(), threshold_access_,
                                                         inference_thresholds_.get(), leak_access_, inference_leaks_.get(),
                                                         nullptr, regional_));
                    CUDA_CHECK(full_shd::normalize_inference_counts(inference_counts_.get(), regions_.get(),
                                                                   ticks, readout_gain, features_.get()));
                    if (census) event_panel::tally<<<8,256>>>(inference_counts_.get(), readout_width, spike_total.get());
                } else {
                    CUDA_CHECK(full_shd::native_forward(native_weights(), plan_.get(), boxes_.get(), final_v_.get(),
                                                       final_spikes_.get(), ticks, external_.get(), tape_.get(),
                                                       nullptr, thresholds(), leaks(), dynamics(), dynamics_tape(), transport()));
                    if (i == 0)
                        check_tape<<<grid(shape::neurons), threads>>>(tape_.get(), final_spikes_.get(), totals_.get(), thresholds());
                    if (adaptive_threshold()) {
                        pool_spikes<true><<<readout_width, threads>>>(tape_.get(), regions_.get(), features_.get(), thresholds(), 0);
                    } else {
                        pool_spikes<false><<<readout_width, threads>>>(tape_.get(), regions_.get(), features_.get(), thresholds(), 0);
                    }
                }
                constexpr float one = 1.f, zero = 0.f;
                BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, readout_width, classes, &one, readout,
                                       readout_width, features_.get(), 1, &zero, logits_.get(), 1));
                loss<<<1, 1>>>(logits_.get(), readout + readout_width * classes, set.labels.get(), row, error_.get(), totals_.get());
                if (training) {
                    grad_readout<<<grid(readout_parameters), threads>>>(features_.get(), error_.get(), readout_gradient);
                    if (train_local) {
                        grad_regions<><<<grid(readout_width), threads>>>(readout, error_.get(), regions_.get(), regional_error_.get(), 0);
                        if (regional_) {
                            backward_adaptive(layout);
                            input_gradient<<<bands, threads>>>(set.frames.get(), row, current_adjoint_.get(),
                                                               gradient_.get() + input_offset());
                        } else {
                            CUDA_CHECK(full_shd::backward(layout, tape_.get(), regional_error_.get(), weights_.get(),
                                                           delta_.get(), gradient_.get(), ticks, loss_scale,
                                                           nullptr, thresholds(), threshold_partials_.get(),
                                                           leaks(), leak_partials_.get()));
                        }
                    }
                    if (++pending == batch_ || i + 1 == count) {
                        optimizer_step(train_local, pending, lr);
                        pending = 0;
                    }
                }
                if (!prediction && (i == 0 || (i + 1) % report_interval == 0)) {
                    Totals progress{};
                    totals_.download(&progress, 1);
                    validate(progress);
                    if (training) {
                        std::fprintf(stderr, "train %u/%u loss=%.5f acc=%.4f elapsed=%.3fs\n",
                            i + 1, count, progress.loss / (i + 1), double(progress.correct) / (i + 1),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                        std::fflush(stderr);
                    }
                }
            }
        }
        if (census) event_panel::report(census, count, spike_total.get(), false);
        Totals totals{};
        totals_.download(&totals, 1);
        validate(totals);
        if (inference_events.begin) {
            float milliseconds = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, inference_events.begin, inference_events.end));
            last_recurrent_seconds_ = double(milliseconds) / 1000.;
        }
        uint32_t updated = 0;
        if (train_local) {
            std::vector<uint8_t> changed(shape::parameters);
            changed_.download(changed.data(), changed.size());
            updated = static_cast<uint32_t>(std::count(changed.begin(), changed.end(), uint8_t{1}));
            if (updated == 0) throw std::runtime_error("training made no recurrent weight changes");
        }
        if (train_local && train_thresholds())
            report_parameters("thresholds", parameters, leak_offset_ - parameters, shape::threshold);
        if (train_local && adaptive_leak())
            report_parameters("leaks", leak_offset_, legacy_count_ - leak_offset_, shape::leak);
        if (train_local && regional_) {
            report_parameters("reset_mix", legacy_count_, shape::regions_count, 0.f);
            report_parameters("adapt_strength", legacy_count_ + shape::regions_count, shape::regions_count, 0.002f);
            report_parameters("adapt_decay", legacy_count_ + 2 * shape::regions_count, shape::regions_count, 0.95f);
            report_parameters("incoming_gain", legacy_count_ + 3 * shape::regions_count, shape::regions_count, 1.f);
            report_parameters("input_gain", input_offset(), bands, input_gain);
            report_parameters("quant_scale", quant_offset(), quant_parameters,
                              lattice_ ? full_shd::lattice_step : quant_init);
            report_parameters("transport_master", edge_offset(), weight_count_ - edge_offset(), 1.f);
        }
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
        return {totals.loss / count, double(totals.correct) / count, elapsed.count(), count, updated};
    }

    size_t weights(float* values, size_t capacity) const {
        if (values != nullptr) {
            if (capacity < std::size_t(weight_count_)) throw std::invalid_argument("checkpoint buffer too small");
            weights_.download(values, weight_count_);
        }
        return weight_count_;
    }

    double last_recurrent_seconds() const { return last_recurrent_seconds_; }
    void warm_start_beam(const float* values, size_t count) {
        if (!beam_ticks_) throw std::invalid_argument("expected a beam scorer model");
        std::vector<float> head(readout_parameters);
        CUDA_CHECK(cudaMemcpy(head.data(), weights_.get() + shape::parameters,
                              head.size() * sizeof(float), cudaMemcpyDeviceToHost));
        init_adaptive_checkpoint(values, count);
        CUDA_CHECK(cudaMemcpy(weights_.get() + shape::parameters, head.data(),
                              head.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> gains(bands, input_gain);
        CUDA_CHECK(cudaMemcpy(weights_.get() + input_offset(), gains.data(),
                              gains.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    BeamMetrics train_beam(const uint8_t* states, const uint8_t* distances, uint32_t count, float lr,
                           bool full_sequence = false) {
        if (beam_weights_ != BeamWeights::Native) throw std::invalid_argument("FP32 beam model is evaluation only");
        if (!(std::isfinite(lr) && lr > 0.f) || !distances)
            throw std::invalid_argument("invalid beam training data or learning rate");
        uint32_t unlabeled_prefix = 0;
        if (full_sequence) {
            if (!count || count > unsigned(std::min(beam_chunk_parents_, batch_)))
                throw std::invalid_argument("the complete beam sequence must fit in one backward tape");
            for (uint32_t i = 0; i < count; ++i) {
                const uint8_t* target = distances + size_t(i) * beam_moves;
                if (target[1] != UINT8_MAX || target[2] != UINT8_MAX)
                    throw std::invalid_argument("beam sequence distances must use only head slot zero");
                if (i == unlabeled_prefix && target[0] == UINT8_MAX) ++unlabeled_prefix;
            }
            if (unlabeled_prefix == count)
                throw std::invalid_argument("the beam sequence has no supervised children");
        }
        prepare_beam(states, count, true);
        beam_distances_.upload(distances, size_t(count) * beam_moves);
        const auto start = std::chrono::steady_clock::now();
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const float* readout = weights_.get() + shape::parameters;
        float* readout_gradient = gradient_.get() + shape::parameters;
        totals_.zero();
        gradient_.zero();
        threshold_partials_.zero();
        leak_partials_.zero();
        changed_.zero();
        int pending = 0;
        // Full-sequence capacity was checked before touching the model. In that case this loop
        // executes once, so no temporal adjoint or optimizer state is cut at a child boundary.
        for (uint32_t first = 0; first < count;) {
            const int parents = std::min({beam_chunk_parents_, batch_ - pending, int(count - first)});
            const unsigned tick_origin = beam_tick_origin_;
            const auto initial = forward_beam(first, parents, true);
            accumulate_beam_distance_gradients(beam_distances_.get() + size_t(first) * beam_moves,
                                               parents, readout, readout_gradient);
            backward_adaptive(layout, parents * beam_ticks_, tick_origin, initial);
            if (unlabeled_prefix) {
                // There is no direct readout gradient in these ticks. A nonzero
                // current adjoint here certifies credit from a later child.
                const size_t entries = size_t(unlabeled_prefix) * beam_ticks_ * shape::regions_count;
                std::vector<float> prefix(entries);
                current_adjoint_.download(prefix.data(), entries);
                float maximum = 0.f;
                for (float value : prefix) {
                    if (!std::isfinite(value))
                        throw std::runtime_error("non-finite current adjoint in unlabeled beam prefix");
                    maximum = std::max(maximum, std::abs(value));
                }
                std::fprintf(stderr, "beam_sequence_unlabeled_prefix children=%u max_abs_adjoint=%.9g\n",
                             unlabeled_prefix, maximum);
            }
            beam_input_gradient<false><<<1, beam_bands>>>(beam_states_.get() + first * beam_size, parents, beam_ticks_,
                current_adjoint_.get(), gradient_.get() + input_offset());
            first += parents;
            pending += parents;
            if (pending == batch_ || first == count) {
                optimizer_step(true, pending, lr);
                pending = 0;
            }
        }
        Totals result{};
        totals_.download(&result, 1);
        validate(result);
        beam_tick_origin_ = 0;
        return {result.loss / count, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                count, result.correct};
    }

    BeamMetrics parent_pulse(const uint8_t* states, uint32_t count, const uint8_t* distances,
                             float lr, float* scores) {
        return parent_pulse(states, count, distances, beam_distances_, lr, scores);
    }

    BeamMetrics parent_pulse(const uint8_t* states, uint32_t count, const float* distances,
                             float lr, float* scores, float readout_weight_scale = 1.f) {
        return parent_pulse(states, count, distances, beam_float_distances_, lr, scores, readout_weight_scale);
    }

    void init_stream_child_heads(int heads = beam_moves) {
        if (!parent_projection_enabled_ || parent_fast_inference_ || residual_weights_.get()
            || beam_tick_origin_ != 0 || step_ != 0)
            throw std::invalid_argument("initialize child heads on a fresh projected linear stream model");
        float* readout = weights_.get() + shape::parameters;
        float* bias = readout + readout_width * classes;
        for (int move = 1; move < heads; ++move) {
            CUDA_CHECK(cudaMemcpy(readout + move * readout_width, readout,
                                  readout_width * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(bias + move, bias, sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }

    BeamMetrics parent_stream(const uint8_t* states, uint32_t count, const float* distances,
                              float lr, bool reset, float* scores) {
        if (!parent_projection_enabled_ || parent_fast_inference_ || residual_weights_.get()
            || beam_ticks_ != beam_parent_pulse_window || !scores || (!reset && !beam_tick_origin_))
            throw std::invalid_argument("expected a projected 100-tick linear model and an initialized parent stream");
        if (distances && !(std::isfinite(lr) && lr > 0.f))
            throw std::invalid_argument("parent-stream training requires positive learning rate");
        prepare_beam(states, count, reset);
        const auto start = std::chrono::steady_clock::now();
        const size_t score_count = size_t(count) * beam_moves;
        int supervised = 0;
        if (distances) {
            for (uint32_t parent = 0; parent < count; ++parent) {
                bool labeled = false;
                for (int move = 0; move < beam_moves; ++move) {
                    const float value = distances[size_t(parent) * beam_moves + move];
                    if (value == beam_masked_distance<float>) continue;
                    if (!(value >= 0.f && std::isfinite(value)))
                        throw std::invalid_argument("invalid parent-stream distance target");
                    labeled = true;
                }
                supervised += int(labeled);
            }
        }
        if (supervised) {
            beam_float_distances_.upload(distances, score_count);
            totals_.zero();
            gradient_.zero();
            threshold_partials_.zero();
            leak_partials_.zero();
            changed_.zero();
            projection_gradient_.zero();
        }
        beam_scores_.resize(score_count);
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const float* readout = weights_.get() + shape::parameters;
        for (uint32_t first = 0; first < count;) {
            const int parents = std::min(beam_chunk_parents_, int(count - first));
            const size_t offset = size_t(first) * beam_moves;
            const unsigned tick_origin = beam_tick_origin_;
            const bool training = supervised && std::any_of(distances + offset,
                distances + offset + size_t(parents) * beam_moves,
                [](float value) { return value != beam_masked_distance<float>; });
            // The carried relay buffers use tagged words on this route, whether this batch has labels or not.
            const auto initial = forward_beam(first, parents, training, nullptr, true, true, true);
            if (!parent_pulse_input_verified_)
                verify_parent_pulse_input(states + size_t(first) * beam_size);
            unpack_beam_scores<<<grid(parents * beam_moves), threads>>>(logits_.get(),
                readout + readout_width * classes, parents, beam_scores_.get() + offset);
            if (training) {
                accumulate_beam_distance_gradients(beam_float_distances_.get() + offset, parents,
                                                  readout, gradient_.get() + shape::parameters);
                backward_adaptive(layout, parents * beam_ticks_, tick_origin, initial);
                parent_projection_gradient<<<grid(shape::regions_count), threads>>>(
                    beam_states_.get() + size_t(first) * beam_size, parents,
                    current_adjoint_.get(), projection_gradient_.get());
            }
            first += parents;
        }
        Totals result{};
        if (supervised) {
            totals_.download(&result, 1);
            validate(result);
        }
        download_parent_scores(scores, score_count);
        if (supervised) {
            optimizer_step(true, supervised, lr, beam_parent_stream_readout_step);
            projection_optimizer_step(supervised, lr);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        return {result.loss / count, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                count, result.correct};
    }

    void init_joint_parent_stream(const float* decoder, size_t count) {
        if ((!decoder && count) || (decoder && count != board_head_parameters))
            throw std::invalid_argument("invalid legacy parent decoder checkpoint");
        if (decoder) {
            constexpr float max = std::numeric_limits<float>::max();
            validate_parameters(decoder, decoder + count, -max, max, "legacy parent decoder");
        }
        init_stream_child_heads(beam_family_size);
        ensure_joint_board_head(decoder);
    }

    BeamMetrics parent_stream_joint(const uint8_t* states, uint32_t count, const float* distances,
                                    const uint8_t* boards, float lr, bool reset, float* scores,
                                    uint8_t* decoded, bool direct = false, const float* bellman_upper = nullptr,
                                    bool ranked = false, const float* ranking_targets = nullptr,
                                    bool rank_progress = false) {
        if (!parent_projection_enabled_ || parent_fast_inference_ || residual_weights_.get()
            || beam_ticks_ != beam_parent_pulse_window || !scores || (!reset && !beam_tick_origin_))
            throw std::invalid_argument("expected a projected 100-tick linear model and an initialized parent stream");
        if (!(std::isfinite(lr) && lr >= 0.f) || (lr > 0.f && (!boards || (!direct && !distances))))
            throw std::invalid_argument("invalid joint parent-stream training targets or learning rate");
        if (bellman_upper && !boards)
            throw std::invalid_argument("Bellman training requires the complete board families");
        if (ranking_targets && (!boards || count > unsigned(beam_chunk_parents_)))
            throw std::invalid_argument("frontier ranking needs a single training layer within the native tape");
        prepare_beam(states, count, reset);
        const auto start = std::chrono::steady_clock::now();
        const size_t score_count = size_t(count) * beam_family_size;
        bool supervised = false;
        if (distances) {
            for (size_t index = 0; index < score_count; ++index) {
                const float value = distances[index];
                if (value == beam_masked_distance<float>) continue;
                if (!(std::isfinite(value) && value >= 0.f))
                    throw std::invalid_argument("invalid joint parent distance target");
                supervised = true;
            }
            beam_float_distances_.upload(distances, score_count);
        }
        if (boards) {
            for (size_t index = 0; index < score_count; ++index) {
                const uint8_t* board = boards + index * beam_size;
                if (board[0] == UINT8_MAX) continue;
                if (std::any_of(board, board + beam_size, [](uint8_t token) { return token >= beam_size; }))
                    throw std::invalid_argument("invalid joint parent reconstruction target");
                supervised = true;
            }
            joint_target_boards_.upload(boards, score_count * beam_size);
        }
        if (bellman_upper) {
            if (std::any_of(bellman_upper, bellman_upper + count, [](float upper) {
                return upper != beam_masked_distance<float> && !(upper >= 0.f && std::isfinite(upper));
            })) {
                throw std::invalid_argument("invalid Bellman upper bound");
            }
            joint_bellman_upper_.upload(bellman_upper, count);
        }
        if (ranking_targets) {
            for (size_t index = 0; index < score_count; ++index) {
                if (index % beam_family_size == 0) continue;
                const float target = ranking_targets[index];
                if (target != beam_masked_distance<float> && !(target >= 0.f && std::isfinite(target)))
                    throw std::invalid_argument("invalid frontier ranking target");
            }
            joint_ranking_targets_.upload(ranking_targets, score_count);
        }
        const bool supervised_scores = distances || (direct && boards);
        if (supervised_scores) totals_.zero();
        const bool training = supervised && lr > 0.f;
        const bool reconstruct = decoded || boards;
        if (reconstruct) ensure_joint_board_head();
        if (boards) joint_board_loss_.zero();
        if (decoded) joint_decoded_boards_.resize(score_count * beam_size);
        if (training) {
            gradient_.zero();
            threshold_partials_.zero();
            leak_partials_.zero();
            changed_.zero();
            projection_gradient_.zero();
            joint_decoder_gradient_.zero();
        }
        beam_scores_.resize(score_count);
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const float* readout = weights_.get() + shape::parameters;
        for (uint32_t first = 0; first < count;) {
            const int parents = std::min(beam_chunk_parents_, int(count - first));
            const size_t offset = size_t(first) * beam_family_size;
            const unsigned tick_origin = beam_tick_origin_;
            const auto initial = forward_beam(first, parents, training, features_.get(), true, true, true);
            if (!parent_pulse_input_verified_)
                verify_parent_pulse_input(states + size_t(first) * beam_size);
            score_beam_features(features_.get(), parents, beam_family_size);
            const float* anchors = distances ? beam_float_distances_.get() + offset : nullptr;
            const uint8_t* board_targets = boards ? joint_target_boards_.get() + offset * beam_size : nullptr;
            float* score_error = training ? error_.get() : nullptr;
            if (rank_progress) {
                joint_beam_score_loss<true, true, true><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
                    anchors, board_targets, bellman_upper ? joint_bellman_upper_.get() + first : nullptr,
                    ranking_targets ? joint_ranking_targets_.get() + offset : nullptr,
                    parents, beam_scores_.get() + offset, score_error, totals_.get());
            } else if (ranked) {
                joint_beam_score_loss<true, true><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
                    anchors, board_targets, bellman_upper ? joint_bellman_upper_.get() + first : nullptr,
                    ranking_targets ? joint_ranking_targets_.get() + offset : nullptr,
                    parents, beam_scores_.get() + offset, score_error, totals_.get());
            } else if (direct) {
                joint_beam_score_loss<true><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
                    anchors, board_targets, bellman_upper ? joint_bellman_upper_.get() + first : nullptr,
                    nullptr, parents, beam_scores_.get() + offset, score_error, totals_.get());
            } else {
                joint_beam_score_loss<false><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
                    anchors, nullptr, nullptr, nullptr, parents, beam_scores_.get() + offset, score_error, totals_.get());
            }
            if (reconstruct) {
                reconstruct_joint_boards(parents, board_targets,
                    decoded ? joint_decoded_boards_.get() + offset * beam_size : nullptr, training);
            }
            if (training) {
                float* gradient = gradient_.get() + shape::parameters;
                for (int p = 0; p < parents; ++p) {
                    const float* error = error_.get() + p * classes;
                    grad_readout<<<grid(readout_parameters), threads>>>(features_.get() + p * readout_width,
                                                                        error, gradient);
                    grad_regions<0><<<grid(readout_width), threads>>>(readout, error, regions_.get(),
                        regional_error_.get() + p * beam_ticks_ * shape::regions_count,
                        beam_ticks_ / readout_bins, joint_board_feature_adjoint_.get() + p * readout_width);
                }
                backward_adaptive(layout, parents * beam_ticks_, tick_origin, initial);
                parent_projection_gradient<<<grid(shape::regions_count), threads>>>(
                    beam_states_.get() + size_t(first) * beam_size, parents,
                    current_adjoint_.get(), projection_gradient_.get());
            }
            first += parents;
        }
        Totals result{};
        if (supervised_scores) {
            totals_.download(&result, 1);
            validate(result);
        }
        double reconstruction_loss = 0.;
        if (boards) {
            joint_board_loss_.download(&reconstruction_loss, 1);
            if (!std::isfinite(reconstruction_loss)) throw std::runtime_error("non-finite joint reconstruction loss");
        }
        download_parent_scores(scores, score_count);
        if (decoded) joint_decoded_boards_.download(decoded, score_count * beam_size);
        if (training) {
            optimizer_step(true, count, lr, beam_parent_stream_readout_step);
            projection_optimizer_step(count, lr);
            joint_board_optimizer_step(count, lr);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        return {(result.loss + joint_board_weight * reconstruction_loss) / count,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), count, result.correct};
    }

    size_t read_joint_board_head(float* output, size_t capacity) {
        if (output) {
            if (capacity < joint_board_parameters) throw std::invalid_argument("joint decoder buffer too small");
            ensure_joint_board_head();
            joint_decoder_weights_.download(output, joint_board_parameters);
        }
        return joint_board_parameters;
    }

    void restore_joint_board_head(const float* weights, size_t count) {
        if (!weights || count != joint_board_parameters) throw std::invalid_argument("invalid joint decoder checkpoint");
        constexpr float max = std::numeric_limits<float>::max();
        validate_parameters(weights, weights + count, -max, max, "joint board decoder");
        ensure_joint_board_head();
        joint_decoder_weights_.upload(weights, count);
        reset_joint_board_optimizer();
    }

    void enable_parent_projection() {
        if (beam_ticks_ != beam_parent_pulse_window || beam_weights_ != BeamWeights::Native)
            throw std::invalid_argument("parent projection requires a native 100-tick model");
        if (parent_projection_enabled_) return;
        std::vector<float> projection(beam_projection_count);
        float gains[beam_bands];
        CUDA_CHECK(cudaMemcpy(gains, weights_.get() + input_offset(), sizeof(gains), cudaMemcpyDeviceToHost));
        for (int event = 0; event < beam_bands; ++event) {
            const int roi = event * shape::regions_count / bands;
            projection[event * shape::regions_count + roi] = gains[event];
        }
        projection_drive_.resize(size_t(beam_chunk_parents_) * shape::regions_count);
        projection_gradient_.resize(beam_projection_count);
        projection_moment_.resize(beam_projection_count);
        projection_variance_.resize(beam_projection_count);
        projection_weights_.upload(projection.data(), projection.size());
        reset_projection_optimizer();
        parent_projection_enabled_ = true;
        parent_pulse_input_verified_ = false;
    }

    size_t read_parent_projection(float* output, size_t capacity) const {
        if (!parent_projection_enabled_) throw std::invalid_argument("parent projection is disabled");
        if (output) {
            if (capacity < beam_projection_count) throw std::invalid_argument("parent projection buffer too small");
            projection_weights_.download(output, beam_projection_count);
        }
        return beam_projection_count;
    }

    void restore_parent_projection(const float* weights, size_t count) {
        if (!parent_projection_enabled_ || !weights || count != beam_projection_count)
            throw std::invalid_argument("invalid parent projection checkpoint or disabled projection");
        validate_parameters(weights, weights + count, -beam_projection_bound, beam_projection_bound,
                            "parent projection");
        projection_weights_.upload(weights, count);
        reset_projection_optimizer();
        parent_pulse_input_verified_ = false;
    }

    void enable_parent_fast_inference() {
        if (!parent_projection_enabled_ || auditory_pair_stream
            || beam_ticks_ != full_shd::inference_bin_ticks * readout_bins)
            throw std::invalid_argument("fast parent inference requires projected 100-tick pulses and regional input");
        parent_fast_inference_ = true;
    }

    void parent_prefix_scores(const uint8_t* states, uint32_t count, float* prefixes) {
        if (!parent_fast_inference_ || !prefixes || residual_weights_.get())
            throw std::invalid_argument("parent prefixes require the projected native affine scorer");
        score_parent_pulses_fast(states, count, nullptr, prefixes);
    }

    void parent_pulse_features(const uint8_t* states, uint32_t count, float* pooled) {
        if (!parent_fast_inference_ || !pooled)
            throw std::invalid_argument("parent pulse features require projected native inference and an output");
        score_parent_pulses_fast(states, count, nullptr, nullptr, pooled);
    }

    void cube_bind(const float* input, const float* readout) {
        if (!input || !readout) throw std::invalid_argument("null cube weights");
        float blank[shape::regions_count]{};
        hybrid_begin(blank, false);
        hybrid_active_ = false;
        cube_input_.upload(input, 289*shape::regions_count);
        cube_head_.upload(readout, cube_outputs*(cube_features+1));
        cube_output_.resize(8*cube_outputs);
#ifdef SHD_CUBE_COUNTS
        cube_reserve(8);
        const char* queue=std::getenv("CUBE_QUEUE");
        cube_queue_=queue && !std::strcmp(queue,"1");
        if (cube_queue_) cube_copies_=8;
        external_.resize(8*25*shape::regions_count);
#endif
        external_.zero();
#ifdef SHD_CUBE_COUNTS
        cube_graphs_.bind();
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
        path_bind();
#endif
#endif
    }
    void cube_reserve(int copies) {
        boxes_.resize(copies*full_shd::native_mailbox_words());
        relay_carry_.resize(copies*full_shd::native_forward_relay_words());
        int dev=0, sms=0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));
        const char* s=std::getenv("CUBE_COPIES");
        cube_copies_=std::min({copies, std::max(1,s ? std::atoi(s) : 2),std::max(1,sms/shape::blocks)});
    }
#ifdef SHD_CUBE_COUNTS
    CubeGraphs cube_graphs_;
    void cube_many(const uint8_t* state, float* out, int n) {
        if (!state || !out || !cube_output_.get() || n<1 || n>8) throw std::invalid_argument("cube frontier size");
        CubeLayer layer{};
        std::memcpy(&layer,state,n*sizeof(CubeBoard));
        for (int j=0;j<n;j++) for (auto v : layer.board[j].color)
            if (v>=6) throw std::invalid_argument("invalid cube color");
        auto& graph = cube_graphs_;
        if (!graph.stream) {
            cube_layer<<<dim3(grid(shape::regions_count),n),threads>>>(layer,cube_input_.get(),external_.get());
            cube_many_body(n,nullptr);
            cube_output_.download(out,n*cube_outputs);
            return;
        }
        const auto stream = graph.stream;
        std::memcpy(graph.host_in,&layer,n*sizeof(CubeBoard));
        auto& executable = graph.exec[n-1];
        if (!executable) {
            cudaGraph_t captured=nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            try {
                CUDA_CHECK(cudaMemcpyAsync(graph.boards.get(),graph.host_in,n*sizeof(CubeBoard),
                                           cudaMemcpyHostToDevice,stream));
                cube_layer_buffer<<<dim3(grid(shape::regions_count),n),threads,0,stream>>>(
                    graph.boards.get(),cube_input_.get(),external_.get());
                cube_many_body(n,stream);
                CUDA_CHECK(cudaMemcpyAsync(graph.host_out,cube_output_.get(),n*cube_outputs*sizeof(float),
                                           cudaMemcpyDeviceToHost,stream));
            } catch(...) {
                cudaStreamEndCapture(stream,&captured);
                if(captured) cudaGraphDestroy(captured);
                throw;
            }
            CUDA_CHECK(cudaStreamEndCapture(stream,&captured));
            auto status = cudaGraphInstantiate(&executable,captured,0);
            cudaGraphDestroy(captured);
            CUDA_CHECK(status);
        }
        CUDA_CHECK(cudaGraphLaunch(executable,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(out,graph.host_out,n*cube_outputs*sizeof(float));
    }
    void cube_many_body(int n, cudaStream_t stream) {
        for (int j=0;j<n;j+=cube_copies_) {
            full_shd::ForwardCarry carry{nullptr,nullptr,stream_activity_.get(),relay_carry_.get()};
            carry.copies=std::min(n-j,cube_copies_);
            carry.queue_ctas=cube_queue_;
            CUDA_CHECK(full_shd::native_forward(native_weights(),plan_.get(),boxes_.get(),final_v_.get(),
                final_spikes_.get(),25,external_.get()+j*25*shape::regions_count,
                tape_.get()+j*2*cube_features,stream,thresholds(),leaks(),dynamics(),{},{},carry));
        }
        cube_head<<<dim3(cube_outputs,n),threads,0,stream>>>(cube_head_.get(),hybrid_pooled_.get(),regions_.get(),
            reinterpret_cast<const unsigned*>(tape_.get()),cube_output_.get());
    }
#endif
    void cube_score(const uint8_t* state, float* out) {
        if (!state || !out || !cube_output_.get()) throw std::invalid_argument("cube model not bound");
        CubeBoard board;
        std::memcpy(&board,state,sizeof(board));
        for (auto x : board.color) if (x>=6) throw std::invalid_argument("invalid cube color");
        cube_input<<<grid(shape::regions_count),threads>>>(board,cube_input_.get(),external_.get());
        const full_shd::ForwardCarry carry{nullptr,nullptr,stream_activity_.get(),relay_carry_.get()};
        CUDA_CHECK(full_shd::native_forward(native_weights(),plan_.get(),boxes_.get(),final_v_.get(),
            final_spikes_.get(),25,external_.get(),tape_.get(),nullptr,thresholds(),leaks(),dynamics(),{},{},carry));
#ifndef SHD_CUBE_COUNTS
        for (int k=0;k<2;++k) {
            pool_spikes<true,0><<<shape::regions_count,threads>>>(tape_.get()+size_t(k*10)*shape::neurons,
                regions_.get(),hybrid_pooled_.get()+k*shape::regions_count,thresholds(),k ? 15 : 10);
        }
#endif
        cube_head<<<cube_outputs,threads>>>(cube_head_.get(),hybrid_pooled_.get(),regions_.get(),
            reinterpret_cast<const unsigned*>(tape_.get()),cube_output_.get());
        cube_output_.download(out,cube_outputs);
    }
#ifdef SHD_CUBE_TRAIN
#include "cube_train_driver.cuh"
#endif
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
#include "cube_path_driver.cuh"
#endif
    CubeTrainProfile train_profile_;
    void hybrid_begin(const float* drive, bool record_gradient) {
        const unsigned last_tick = hybrid_boundaries.back();
        if (!drive || !regional_ || !continuous_ || beam_weights_ != BeamWeights::Native || beam_ticks_ != last_tick)
            throw std::invalid_argument("hybrid trajectory requires a native 100-tick beam model and regional currents");
        validate_parameters(drive, drive + shape::regions_count, -max_half_current, max_half_current, "hybrid current");
        hybrid_active_ = false;
        cube_timing_ = !record_gradient && cube_profile_.begin();
        if(record_gradient) train_profile_.begin();
        hybrid_drive_.upload(drive, shape::regions_count);
        hybrid_pooled_.resize(hybrid_features);
        hybrid_pooled_.zero();
        if (cube_timing_) cube_profile_.mark(1);
        tape_.resize(size_t(last_tick) * shape::neurons);
        external_.resize(size_t(last_tick) * shape::regions_count);
        final_v_.resize(shape::neurons);
        final_spikes_.resize(shape::neurons);
        resumed_voltage_.resize(shape::neurons);
        resumed_spikes_.resize(shape::neurons);
        stream_activity_.resize(shape::regions_count);
        relay_carry_.resize(full_shd::native_forward_relay_words());
        materialize();
        hybrid_completed_ = 0;
        hybrid_write_resumed_ = false;
        hybrid_record_gradient_ = record_gradient;
        hybrid_active_ = true;
    }

    void hybrid_advance(unsigned until_tick, float* pooled) {
        const auto end = std::find(hybrid_boundaries.begin() + hybrid_completed_ + 1,
                                   hybrid_boundaries.end(), until_tick);
        if (!pooled || !hybrid_active_ || end == hybrid_boundaries.end())
            throw std::invalid_argument("hybrid advancement needs an active trajectory and a later cutoff of 10, 25, 50 or 100 ticks");
        hybrid_active_ = false;
        const unsigned origin = hybrid_boundaries[hybrid_completed_];
        const unsigned frames = until_tick - origin;
        const bool profile = cube_timing_ && origin == 0 && frames == 25;
        const size_t completed = end - hybrid_boundaries.begin();
        const size_t region_offset = size_t(origin) * shape::regions_count;
        float* next_voltage = hybrid_write_resumed_ ? resumed_voltage_.get() : final_v_.get();
        uint32_t* next_spikes = hybrid_write_resumed_ ? resumed_spikes_.get() : final_spikes_.get();
        const float* previous_voltage = hybrid_write_resumed_ ? final_v_.get() : resumed_voltage_.get();
        const uint32_t* previous_spikes = hybrid_write_resumed_ ? final_spikes_.get() : resumed_spikes_.get();
        const full_shd::ForwardCarry carry{origin ? previous_voltage : nullptr, origin ? previous_spikes : nullptr,
                                          stream_activity_.get(), relay_carry_.get()};
        full_shd::DynamicsTape dynamics_trace;
        full_shd::FullTransport transport_trace;
        if (hybrid_record_gradient_) {
            dynamics_trace = {adaptation_tape_.get() + region_offset, incoming_tape_.get() + region_offset,
                              portal_count_tape_.get() + region_offset};
            transport_trace = {published_masks_.get() + full_shd::transport_mask_words(origin),
                               observed_routes_.get() + full_shd::transport_observation_words(origin), origin};
        }
        make_hybrid_current<<<grid(frames * shape::regions_count), threads>>>(
            hybrid_drive_.get(), origin, frames, external_.get());
        if (profile) cube_profile_.mark(2);
        train_profile_.mark(1);
        CUDA_CHECK(full_shd::native_forward(native_weights(), plan_.get(), boxes_.get(), next_voltage, next_spikes,
            frames, external_.get(), tape_.get() + size_t(origin) * shape::neurons, nullptr, thresholds(), leaks(),
            dynamics(), dynamics_trace, transport_trace, carry));
        if (profile) cube_profile_.mark(3);
        train_profile_.mark(2);
        for (size_t interval = hybrid_completed_; interval < completed; ++interval) {
            const unsigned begin = hybrid_boundaries[interval];
            const unsigned length = hybrid_boundaries[interval + 1] - begin;
            pool_spikes<true, 0><<<shape::regions_count, threads>>>(tape_.get() + size_t(begin) * shape::neurons,
                regions_.get(), hybrid_pooled_.get() + interval * shape::regions_count, thresholds(), length);
        }
        if (profile) cube_profile_.mark(4);
        train_profile_.mark(3);
        hybrid_pooled_.download(pooled, hybrid_features);
        if (profile) cube_profile_.finish();
        hybrid_completed_ = completed;
        hybrid_write_resumed_ = !hybrid_write_resumed_;
        hybrid_active_ = true;
    }

    void hybrid_backward(const float* pooled_adjoint, float lr, float* drive_adjoint,
                         unsigned index = 0, unsigned count = 1) {
        if (index >= count || count > 65536 || index != hybrid_pending_ ||
            (index && (count != hybrid_batch_size_ || lr != hybrid_batch_lr_)))
            throw std::invalid_argument("inconsistent hybrid gradient batch");
        if (!hybrid_active_ || !hybrid_record_gradient_ || !hybrid_completed_ || !pooled_adjoint || !drive_adjoint
            || !std::isfinite(lr) || lr < 0.f)
            throw std::invalid_argument("hybrid backward needs a recorded forward trajectory and valid adjoints");
        const size_t completed_features = hybrid_completed_ * shape::regions_count;
        validate_parameters(pooled_adjoint, pooled_adjoint + completed_features,
                            -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), "hybrid adjoints");
        hybrid_active_ = false;
        hybrid_pooled_.upload(pooled_adjoint, completed_features);
        train_profile_.mark(4);
        for (size_t interval = 0; interval < hybrid_completed_; ++interval) {
            const unsigned begin = hybrid_boundaries[interval];
            const unsigned length = hybrid_boundaries[interval + 1] - begin;
            hybrid_regional_adjoint<<<grid(shape::regions_count), threads>>>(
                hybrid_pooled_.get() + interval * shape::regions_count, regions_.get(), length,
                regional_error_.get() + size_t(begin) * shape::regions_count);
        }
        const bool train_weights = lr > 0.f;
        if (train_weights && index == 0) {
            gradient_.zero();
            threshold_partials_.zero();
            leak_partials_.zero();
            changed_.zero();
        }
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const unsigned frames = hybrid_boundaries[hybrid_completed_];
        train_profile_.mark(5);
        backward_adaptive(layout, frames, 0, {}, train_weights);
        hybrid_drive_adjoint<<<grid(shape::regions_count), threads>>>(
            current_adjoint_.get(), frames, hybrid_drive_.get());
        if (train_weights && index + 1 == count) optimizer_step(true, count, lr, 0.f);
        hybrid_drive_.download(drive_adjoint, shape::regions_count);
        train_profile_.finish();
        hybrid_pending_ = index + 1 == count ? 0 : index + 1;
        hybrid_batch_size_ = count;
        hybrid_batch_lr_ = lr;
    }

    void parent_signed_readout(const uint8_t* states, uint32_t count, const float* head,
                               float* scores, float* pooled) {
        if (!parent_fast_inference_ || (!pooled && (!head || !scores)))
            throw std::invalid_argument("signed features require projected native inference and an output");
        prepare_beam_states(states, count, true);
        materialize();
        if (pooled) {
            beam_features_.resize(size_t(count) * signed_readout_width);
        } else {
            parent_signed_counts_.resize(size_t(count) * readout_width);
            beam_scores_.resize(count);
            upload_frontier_head(head, 1 + signed_readout_width);
        }
        const std::lock_guard<std::mutex> lock(constant_mutex_);
        prepare_inference_parameters();
        for (uint32_t parent = 0; parent < count; ++parent) {
            const size_t board_offset = size_t(parent) * beam_size;
            stamp_projected_parents(beam_states_.get() + board_offset, 1);
            uint32_t* packed = pooled ? inference_counts_.get()
                : parent_signed_counts_.get() + size_t(parent) * readout_width;
            CUDA_CHECK(full_shd::native_inference_signed(native_weights(), plan_.get(), boxes_.get(), beam_ticks_,
                external_.get(), packed, threshold_access_, inference_thresholds_.get(),
                leak_access_, inference_leaks_.get(), nullptr, regional_));
            if (pooled)
                CUDA_CHECK(full_shd::normalize_signed_inference_counts(packed, regions_.get(), beam_ticks_,
                    readout_gain, beam_features_.get() + size_t(parent) * signed_readout_width));
            receipt_parent_pulse(states + board_offset);
        }
        if (pooled) {
            beam_features_.download(pooled, size_t(count) * signed_readout_width);
        } else {
            score_signed_parents<<<count, threads>>>(parent_signed_counts_.get(), regions_.get(),
                                                      frontier_head_.get(), beam_scores_.get());
            download_parent_scores(scores, count);
        }
    }

    void score_frontier_window(const uint8_t* states, uint32_t count, const float* head,
                               float* scores, float* features, bool slot_heads = false) {
        if (!parent_fast_inference_ || count > frontier_slots || (!scores && !features) || (scores && !head))
            throw std::invalid_argument("frontier window requires projected fast inference, supported board count and an output");
        prepare_beam_states(states, count, true);
        materialize();
        if (scores) {
            upload_frontier_head(head, slot_heads ? frontier_head_params * frontier_slots : frontier_head_params);
            beam_scores_.resize(count);
        }
        const std::lock_guard<std::mutex> lock(constant_mutex_);
        prepare_inference_parameters();
        stamp_projected_frontier(count);
        CUDA_CHECK(full_shd::native_inference(native_weights(), plan_.get(), boxes_.get(), frontier_window_ticks,
            external_.get(), inference_counts_.get(), threshold_access_, inference_thresholds_.get(),
            leak_access_, inference_leaks_.get(), nullptr, regional_));
        if (scores && slot_heads)
            score_frontier<true, true><<<count, threads>>>(inference_counts_.get(), nullptr, regions_.get(),
                frontier_head_.get(), beam_scores_.get());
        else if (scores)
            score_frontier<true><<<count, threads>>>(inference_counts_.get(), nullptr, regions_.get(),
                frontier_head_.get(), beam_scores_.get());
        if (features) {
            CUDA_CHECK(full_shd::normalize_inference_counts(inference_counts_.get(), regions_.get(),
                                                           frontier_window_ticks, readout_gain, features_.get()));
            features_.download(features, frontier_features);
        }
        if (scores) download_parent_scores(scores, count);
    }

    void train_frontier_window(const uint8_t* states, uint32_t count, const float* head, const float* targets,
                               float lr, float* scores, float* features) {
        if (!parent_projection_enabled_ || beam_weights_ != BeamWeights::Native || beam_chunk_parents_ != 1
            || count > frontier_slots || !head || !targets || !(std::isfinite(lr) && lr > 0.f))
            throw std::invalid_argument("frontier training requires projected native windows and labels");
        int supervised = 0;
        for (uint32_t slot = 0; slot < count; ++slot) {
            if (targets[slot] == beam_masked_distance<float>) continue;
            if (!(std::isfinite(targets[slot]) && targets[slot] >= 0.f))
                throw std::invalid_argument("invalid frontier distance target");
            ++supervised;
        }
        if (!supervised) throw std::invalid_argument("frontier training window has no labeled board");
        prepare_beam(states, count, true);
        upload_frontier_head(head);
        beam_float_distances_.upload(targets, count);
        beam_scores_.resize(count);
        gradient_.zero();
        threshold_partials_.zero();
        leak_partials_.zero();
        changed_.zero();
        projection_gradient_.zero();

        stamp_projected_frontier(count);
        const full_shd::ForwardCarry clean{nullptr, nullptr, stream_activity_.get(), relay_carry_.get()};
        CUDA_CHECK(full_shd::native_forward(native_weights(), plan_.get(), boxes_.get(), final_v_.get(),
            final_spikes_.get(), frontier_window_ticks, external_.get(), tape_.get(), nullptr, thresholds(), leaks(),
            dynamics(), dynamics_tape(), transport(), clean));
        pool_spikes<true><<<frontier_features, threads>>>(tape_.get(), regions_.get(), features_.get(),
                                                        thresholds(), full_shd::inference_bin_ticks);
        score_frontier<false><<<count, threads>>>(nullptr, features_.get(), regions_.get(),
                                                  frontier_head_.get(), beam_scores_.get());
        frontier_regional_adjoint<<<grid(frontier_features), threads>>>(beam_scores_.get(),
            beam_float_distances_.get(), count, frontier_head_.get(), regions_.get(), regional_error_.get());
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        backward_adaptive(layout, frontier_window_ticks);
        frontier_projection_gradient<<<grid(shape::regions_count), threads>>>(beam_states_.get(), count,
            current_adjoint_.get(), projection_gradient_.get());
        optimizer_step(true, supervised, lr);
        projection_optimizer_step(supervised, lr);
        if (scores) download_parent_scores(scores, count);
        if (features) features_.download(features, frontier_features);
        if (!scores && !features) CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void parent_branch_scores(const uint8_t* pairs, uint32_t count, bool carry, float* scores) {
        if (!parent_projection_enabled_ || beam_chunk_parents_ != 2 || beam_ticks_ != beam_parent_pulse_window
            || !scores || !count || count > unsigned(std::numeric_limits<int>::max() / (2 * beam_size)))
            throw std::invalid_argument("branch probe requires projected two-board 100-tick windows");
        prepare_beam(pairs, 2 * count, true);
        const float* biases = weights_.get() + shape::parameters + readout_width * classes;
        const size_t score_count = size_t(count) * beam_moves;
        beam_scores_.resize(score_count);
        for (uint32_t pair = 0; pair < count; ++pair) {
            beam_tick_origin_ = 0;
            forward_beam(2 * pair + unsigned(!carry), carry ? 2 : 1, false, nullptr, true, true, false);
            const float* child_logits = logits_.get() + (carry ? classes : 0);
            unpack_beam_scores<<<1, beam_moves>>>(child_logits, biases, 1,
                beam_scores_.get() + size_t(pair) * beam_moves);
        }
        download_parent_scores(scores, score_count);
        beam_tick_origin_ = 0;
    }

    void enable_parent_residual() {
        if (!parent_projection_enabled_)
            throw std::invalid_argument("parent residual requires the projected native parent-pulse model");
        if (residual_weights_.get()) return;
        std::vector<float> weights(residual_parameters);
        std::mt19937 rng(model_seed_ ^ 0xa511e9b3u);
        std::normal_distribution<float> normal(0.f, std::sqrt(2.f / board_head_width));
        for (int i = 0; i < residual_first_weights; ++i) weights[i] = normal(rng);
        residual_gradient_.resize(residual_parameters);
        residual_moment_.resize(residual_parameters);
        residual_variance_.resize(residual_parameters);
        residual_activation_.resize(residual_hidden);
        residual_hidden_adjoint_.resize(residual_hidden);
        residual_feature_adjoint_.resize(board_head_width);
        reset_residual_optimizer();
        residual_weights_.upload(weights.data(), weights.size());
    }

    size_t read_parent_residual(float* output, size_t capacity) const {
        if (!residual_weights_.get()) throw std::invalid_argument("parent residual is disabled");
        if (output) {
            if (capacity < residual_parameters) throw std::invalid_argument("parent residual buffer too small");
            residual_weights_.download(output, residual_parameters);
        }
        return residual_parameters;
    }

    void restore_parent_residual(const float* weights, size_t count) {
        if (!weights || count != residual_parameters) throw std::invalid_argument("invalid parent residual checkpoint");
        constexpr float max = std::numeric_limits<float>::max();
        validate_parameters(weights, weights + count, -max, max, "parent residual weights");
        enable_parent_residual();
        residual_weights_.upload(weights, count);
        reset_residual_optimizer();
    }

    BeamBoardMetrics reconstruct_parents(const uint8_t* states, uint32_t count, const float* distances,
                                          float lr, float readout_weight_scale, float auxiliary_weight) {
        if (!(std::isfinite(lr) && lr >= 0.f && std::isfinite(readout_weight_scale) && readout_weight_scale > 0.f
              && std::isfinite(auxiliary_weight) && auxiliary_weight >= 0.f))
            throw std::invalid_argument("invalid board reconstruction learning rate or loss weight");
        ensure_board_head();
        prepare_beam(states, count, true);
        constexpr float masked = beam_masked_distance<float>;
        const auto labeled = [distances](uint32_t parent) {
            return distances && distances[size_t(parent) * beam_moves] != masked;
        };
        bool supervised = false;
        if (distances) {
            for (uint32_t parent = 0; parent < count; ++parent) {
                const float* target = distances + size_t(parent) * beam_moves;
                if ((labeled(parent) && !(std::isfinite(target[0]) && target[0] >= 0.f))
                    || target[1] != masked || target[2] != masked)
                    throw std::invalid_argument("board reconstruction requires scalar distance in slot zero only");
                supervised |= labeled(parent);
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const bool train_head = lr > 0.f;
        const bool train_snn = train_head && (supervised || auxiliary_weight > 0.f);
        const bool train_residual = train_head && supervised && residual_weights_.get();
        if (supervised) {
            beam_float_distances_.upload(distances, size_t(count) * beam_moves);
            totals_.zero();
        }
        board_totals_.zero();
        if (train_head) board_gradient_.zero();
        if (train_residual) residual_gradient_.zero();
        if (train_snn) {
            gradient_.zero();
            threshold_partials_.zero();
            leak_partials_.zero();
            changed_.zero();
            projection_gradient_.zero();
        }
        const float* readout = weights_.get() + shape::parameters;
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        constexpr float one = 1.f, zero = 0.f;
        for (uint32_t parent = 0; parent < count; ++parent) {
            const bool has_distance = labeled(parent);
            const bool backward = train_snn && (has_distance || auxiliary_weight > 0.f);
            const auto initial = forward_parent_pulse(states, parent, backward);
            if (has_distance) {
                const float* target = beam_float_distances_.get() + size_t(parent) * beam_moves;
                if (backward)
                    accumulate_beam_distance_gradients(target, 1, readout, gradient_.get() + shape::parameters,
                                                        train_residual);
                else
                    beam_loss<float><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
                                              target, 1, error_.get(), totals_.get());
            }
            const uint8_t* state = beam_states_.get() + size_t(parent) * beam_size;
            BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, board_head_width, beam_bands,
                &one, board_weights_.get(), board_head_width, features_.get(), 1, &zero, board_logits_.get(), 1));
            board_reconstruction_loss<<<1, beam_size>>>(state, board_logits_.get(), board_weights_.get() + board_head_weights,
                train_head ? board_error_.get() : nullptr, board_totals_.get());
            if (train_head) {
                BLAS_CHECK(cublasSger(blas_.get(), board_head_width, beam_bands, &one,
                    features_.get(), 1, board_error_.get(), 1, board_gradient_.get(), board_head_width));
                BLAS_CHECK(cublasSaxpy(blas_.get(), beam_bands, &one,
                    board_error_.get(), 1, board_gradient_.get() + board_head_weights, 1));
            }
            if (!backward) continue;
            if (auxiliary_weight > 0.f) {
                BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_N, board_head_width, beam_bands,
                    &auxiliary_weight, board_weights_.get(), board_head_width, board_error_.get(), 1,
                    &zero, board_feature_adjoint_.get(), 1));
                if (has_distance) {
                    early_regional_adjoint<true><<<grid(board_head_width), threads>>>(
                        board_feature_adjoint_.get(), regions_.get(), regional_error_.get());
                } else {
                    early_regional_adjoint<false><<<grid(readout_width), threads>>>(
                        board_feature_adjoint_.get(), regions_.get(), regional_error_.get());
                }
            }
            backward_adaptive(layout, beam_ticks_, 0, initial);
            parent_projection_gradient<<<grid(shape::regions_count), threads>>>(
                state, 1, current_adjoint_.get(), projection_gradient_.get());
        }
        Totals distance_result{};
        if (supervised) {
            totals_.download(&distance_result, 1);
            validate(distance_result);
        }
        BoardTotals board_result;
        board_totals_.download(&board_result, 1);
        if (!std::isfinite(board_result.loss)) throw std::runtime_error("non-finite board reconstruction loss");
        if (train_snn) {
            optimizer_step(true, count, lr, readout_weight_scale);
            projection_optimizer_step(count, lr);
        }
        if (train_residual) residual_optimizer_step(count, lr);
        if (train_head) {
            ++board_head_step_;
            const float correction1 = 1.f / (1.f - std::pow(0.9f, board_head_step_));
            const float correction2 = 1.f / (1.f - std::pow(0.999f, board_head_step_));
            update_dense_head<board_head_parameters><<<grid(board_head_parameters), threads>>>(
                board_weights_.get(), board_gradient_.get(), board_moment_.get(), board_variance_.get(),
                1.f / count, lr, correction1, correction2);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        beam_tick_origin_ = 0;
        return {distance_result.loss / count, board_result.loss / count,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                count, board_result.tokens_correct, board_result.boards_correct};
    }

    size_t read_board_head(float* output, size_t capacity) {
        if (output) {
            if (capacity < board_head_parameters) throw std::invalid_argument("board head buffer too small");
            ensure_board_head();
            board_weights_.download(output, board_head_parameters);
        }
        return board_head_parameters;
    }

    void restore_board_head(const float* weights, size_t count) {
        if (!weights || count != board_head_parameters) throw std::invalid_argument("invalid board head checkpoint");
        constexpr float max = std::numeric_limits<float>::max();
        validate_parameters(weights, weights + count, -max, max, "board head weights");
        ensure_board_head();
        board_weights_.upload(weights, count);
        reset_board_optimizer();
    }

    template<class Distance>
    BeamMetrics parent_pulse(const uint8_t* states, uint32_t count, const Distance* distances,
                             Device<Distance>& device_distances, float lr, float* scores,
                             float readout_weight_scale = 1.f) {
        if (!states || !scores || beam_ticks_ != beam_parent_pulse_window || beam_chunk_parents_ != 1)
            throw std::invalid_argument("parent pulses require a single-parent 100-tick model and score output");
        if (distances && (beam_weights_ != BeamWeights::Native || !(std::isfinite(lr) && lr > 0.f)))
            throw std::invalid_argument("parent-pulse training requires native weights and positive learning rate");
        if (!(std::isfinite(readout_weight_scale) && readout_weight_scale > 0.f))
            throw std::invalid_argument("parent-pulse training requires a finite positive readout weight scale");
        if (!distances && parent_fast_inference_)
            return score_parent_pulses_fast(states, count, scores);
        prepare_beam(states, count, true);
        const auto start = std::chrono::steady_clock::now();
        const auto labeled = [distances](uint32_t parent) {
            const Distance* first = distances + size_t(parent) * beam_moves;
            return std::any_of(first, first + beam_moves,
                               [](Distance label) { return label != beam_masked_distance<Distance>; });
        };
        int supervised = 0;
        bool train_residual = false;
        if (distances) {
            if constexpr (std::is_same_v<Distance, float>) {
                for (size_t i = 0; i < size_t(count) * beam_moves; ++i) {
                    const float distance = distances[i];
                    if (distance != beam_masked_distance<float>
                        && !(distance >= 0.f && std::isfinite(distance)))
                        throw std::invalid_argument("invalid floating-point beam distance");
                }
            }
            for (uint32_t parent = 0; parent < count; ++parent) {
                supervised += int(labeled(parent));
                train_residual |= residual_weights_.get()
                    && distances[size_t(parent) * beam_moves] != beam_masked_distance<Distance>;
            }
        }
        if (supervised) {
            device_distances.upload(distances, size_t(count) * beam_moves);
            totals_.zero();
            gradient_.zero();
            threshold_partials_.zero();
            leak_partials_.zero();
            changed_.zero();
            if (parent_projection_enabled_) projection_gradient_.zero();
            if (train_residual) residual_gradient_.zero();
        }
        const auto score_count = size_t(count) * beam_moves;
        beam_scores_.resize(score_count);
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const float* readout = weights_.get() + shape::parameters;
        for (uint32_t parent = 0; parent < count; ++parent) {
            const bool train_parent = supervised && labeled(parent);
            const auto initial = forward_parent_pulse(states, parent, train_parent);
            unpack_beam_scores<<<1, beam_moves>>>(logits_.get(), readout + readout_width * classes,
                1, beam_scores_.get() + size_t(parent) * beam_moves);
            if (train_parent) {
                accumulate_beam_distance_gradients(device_distances.get() + size_t(parent) * beam_moves,
                                                   1, readout, gradient_.get() + shape::parameters, train_residual);
                backward_adaptive(layout, beam_ticks_, 0, initial);
                const uint8_t* state = beam_states_.get() + size_t(parent) * beam_size;
                if (parent_projection_enabled_)
                    parent_projection_gradient<<<grid(shape::regions_count), threads>>>(
                        state, 1, current_adjoint_.get(), projection_gradient_.get());
                else
                    beam_input_gradient<true><<<1, beam_bands>>>(state, 1, beam_ticks_,
                        current_adjoint_.get(), gradient_.get() + input_offset());
            }
        }
        Totals result{};
        if (supervised) {
            totals_.download(&result, 1);
            validate(result);
        }
        download_parent_scores(scores, score_count);
        if (supervised) {
            optimizer_step(true, supervised, lr, readout_weight_scale);
            if (parent_projection_enabled_) projection_optimizer_step(supervised, lr);
            if (train_residual) residual_optimizer_step(supervised, lr);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        beam_tick_origin_ = 0;
        return {result.loss / count, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                count, result.correct};
    }

    BeamParentPulseReceipt parent_pulse_receipt() const {
        if (parent_pulse_receipt_.clean_parent_forwards == 0)
            throw std::runtime_error("parent-pulse receipt requires a forward");
        return parent_pulse_receipt_;
    }

    BeamMetrics train_beam_adjoint(const uint8_t* states, uint32_t count, float lr,
                                  const uint32_t* chunk_end_offsets, uint32_t chunk_count,
                                  BeamSequenceAdjoint callback, void* context, bool reset_state,
                                  bool retain_state) {
        if (beam_weights_ != BeamWeights::Native) throw std::invalid_argument("FP32 beam model is evaluation only");
        if (!reset_state && beam_tick_origin_ == 0)
            throw std::invalid_argument("expected reset at the start of the beam training stream");
        if (!(std::isfinite(lr) && lr > 0.f) || !chunk_end_offsets || !callback ||
            !chunk_count || chunk_count > count || chunk_end_offsets[chunk_count - 1] != count)
            throw std::invalid_argument("invalid beam adjoint data, chunk offsets or learning rate");
        uint32_t largest_chunk = 0;
        uint32_t first = 0;
        for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            const uint32_t end = chunk_end_offsets[chunk];
            if (end <= first || end > count || end - first > unsigned(beam_chunk_parents_))
                throw std::invalid_argument("beam adjoint chunk exceeds its backward tape");
            largest_chunk = std::max(largest_chunk, end - first);
            first = end;
        }

        prepare_beam(states, count, reset_state);
        const auto start = std::chrono::steady_clock::now();
        const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
        const float* readout = weights_.get() + shape::parameters;
        float* readout_gradient = gradient_.get() + shape::parameters;
        float bias = 0.f;
        CUDA_CHECK(cudaMemcpy(&bias, readout + readout_width * classes, sizeof(bias), cudaMemcpyDeviceToHost));
        gradient_.zero();
        threshold_partials_.zero();
        leak_partials_.zero();
        changed_.zero();

        std::vector<float> scores(largest_chunk), derivatives(largest_chunk);
        std::vector<float> errors(size_t(largest_chunk) * classes, 0.f);
        first = 0;
        for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            const uint32_t end = chunk_end_offsets[chunk];
            const int parents = int(end - first);
            const int frames = parents * beam_ticks_;
            const unsigned tick_origin = beam_tick_origin_;
            const auto initial = forward_beam(first, parents, true);
            CUDA_CHECK(cudaMemcpy2D(scores.data(), sizeof(float), logits_.get(), classes * sizeof(float),
                                    sizeof(float), parents, cudaMemcpyDeviceToHost));
            for (int p = 0; p < parents; ++p) {
                scores[p] += bias;
                if (!std::isfinite(scores[p])) throw std::runtime_error("non-finite beam adjoint score");
            }
            std::fill_n(derivatives.begin(), parents, 0.f);
            const int result = callback(context, first, unsigned(parents), scores.data(), derivatives.data());
            if (result == beam_adjoint_skip_update && retain_state && chunk_count == 1) {
                return {0., std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        count, 0};
            }
            if (result != 0)
                throw std::runtime_error("beam adjoint callback failed");
            for (int p = 0; p < parents; ++p) {
                if (!std::isfinite(derivatives[p])) throw std::runtime_error("non-finite beam adjoint derivative");
                errors[p * classes] = derivatives[p];
            }
            error_.upload(errors.data(), size_t(parents) * classes);
            for (int p = 0; p < parents; ++p) {
                const float* error = error_.get() + p * classes;
                grad_readout<<<grid(readout_parameters), threads>>>(features_.get() + p * readout_width,
                                                                    error, readout_gradient);
                grad_regions<0><<<grid(readout_width), threads>>>(readout, error, regions_.get(),
                    regional_error_.get() + p * beam_ticks_ * shape::regions_count, beam_ticks_ / readout_bins);
            }
            backward_adaptive(layout, frames, tick_origin, initial);
            beam_input_gradient<false><<<1, beam_bands>>>(beam_states_.get() + first * beam_size, parents, beam_ticks_,
                current_adjoint_.get(), gradient_.get() + input_offset());
            first = end;
        }
        optimizer_step(true, 1, lr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        if (!retain_state) beam_tick_origin_ = 0;
        return {0., std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), count, 0};
    }

    uint64_t beam_stream_ticks() const { return beam_tick_origin_; }

    void score_beam(const uint8_t* states, uint32_t count, bool reset, float* scores) {
        if (!scores || (!reset && beam_tick_origin_ == 0))
            throw std::invalid_argument("expected score output and a reset at the first beam layer");
        prepare_beam(states, count, reset);
        beam_scores_.resize(size_t(count) * beam_moves);
        const float* biases = weights_.get() + shape::parameters + readout_width * classes;
        for (uint32_t first = 0; first < count;) {
            const int parents = std::min(beam_chunk_parents_, int(count - first));
            forward_beam(first, parents, false);
            unpack_beam_scores<<<grid(parents * beam_moves), threads>>>(
                logits_.get(), biases, parents, beam_scores_.get() + first * beam_moves);
            first += parents;
        }
        beam_scores_.download(scores, size_t(count) * beam_moves);
    }

    void get_beam_features(const uint8_t* states, uint32_t count, bool reset, float* features) {
        if (!features || (!reset && beam_tick_origin_ == 0))
            throw std::invalid_argument("expected feature output and a reset at the first beam layer");
        prepare_beam(states, count, reset);
        const size_t feature_count = size_t(count) * readout_width;
        beam_features_.resize(feature_count);
        for (uint32_t first = 0; first < count;) {
            const int parents = std::min(beam_chunk_parents_, int(count - first));
            forward_beam(first, parents, false, beam_features_.get() + size_t(first) * readout_width);
            first += parents;
        }
        beam_features_.download(features, feature_count);
    }

    void begin_spike_probe() {
        if (beam_ticks_ != spike_probe_ticks || beam_weights_ != BeamWeights::Native)
            throw std::invalid_argument("spike probe needs native lattice weights and 100 ticks per child");
        spike_probe_covariance_.resize(spike_probe_width);
        spike_probe_mixed_.resize(spike_probe_width);
        spike_probe_covariance_.zero();
        spike_probe_mixed_.zero();
        spike_probe_triples_ = 0;
        spike_probe_variants_ = 0;
        beam_tick_origin_ = 0;
    }

    void spike_probe_layer(const uint8_t* states, uint32_t count, bool reset, const float* targets,
                           const uint8_t* keep, float* pooled_out, float* raw_scores) {
        if (!spike_probe_covariance_.get() || !count || count > unsigned(beam_chunk_parents_)
            || (!reset && !beam_tick_origin_) || (!targets && keep)
            || (targets && (count % beam_moves || spike_probe_variants_))
            || (raw_scores && !spike_probe_variants_))
            throw std::invalid_argument("invalid spike probe layer, tape capacity, or fit/score phase");
        unsigned kept = 0;
        if (targets) {
            for (unsigned group = 0; group < count / beam_moves; ++group) {
                if (keep && !keep[group]) continue;
                for (int child = 0; child < beam_moves; ++child)
                    if (!std::isfinite(targets[group * beam_moves + child]))
                        throw std::invalid_argument("non-finite spike probe target in a retained sibling triple");
                ++kept;
            }
            if (kept > std::numeric_limits<uint32_t>::max() - spike_probe_triples_)
                throw std::invalid_argument("too many spike probe training triples");
        }
        prepare_beam(states, count, reset);
        forward_beam(0, count, false, features_.get(), pooled_out != nullptr);
        if (kept) {
            spike_probe_targets_.upload(targets, count);
            if (keep) spike_probe_keep_.upload(keep, count / beam_moves);
            accumulate_spike_probe<<<grid(spike_probe_width), threads>>>(
                tape_.get(), thresholds(), spike_probe_targets_.get(), keep ? spike_probe_keep_.get() : nullptr,
                count / beam_moves, spike_probe_covariance_.get(), spike_probe_mixed_.get());
            CUDA_CHECK(cudaGetLastError());
        }
        if (raw_scores) {
            const int outputs = count * spike_probe_variants_;
            spike_probe_score_tiles_.resize(size_t(outputs) * spike_probe_score_blocks);
            spike_probe_scores_.resize(outputs);
            score_spike_probe_tiles<<<dim3(spike_probe_score_blocks, count), threads>>>(
                tape_.get(), thresholds(), spike_probe_covariance_.get(), spike_probe_mixed_.get(),
                spike_probe_penalties_.get(), spike_probe_variants_, spike_probe_score_tiles_.get());
            CUDA_CHECK(cudaGetLastError());
            finish_spike_probe_scores<<<outputs, threads>>>(
                spike_probe_score_tiles_.get(), spike_probe_scores_.get());
            CUDA_CHECK(cudaGetLastError());
            spike_probe_scores_.download(raw_scores, outputs);
        }
        if (pooled_out) features_.download(pooled_out, size_t(count) * readout_width);
        if (!raw_scores && !pooled_out) CUDA_CHECK(cudaStreamSynchronize(nullptr));
        spike_probe_triples_ += kept;
    }

    void finish_spike_probe(const float* regularizers, uint32_t count, uint32_t triple_count) {
        if (!regularizers || !count || count > spike_probe_max_regularizers || !triple_count
            || triple_count != spike_probe_triples_)
            throw std::invalid_argument("invalid spike probe regularizers or retained training triple count");
        float penalties[spike_probe_max_regularizers];
        for (uint32_t r = 0; r < count; ++r) {
            penalties[r] = regularizers[r] * float(triple_count);
            if (regularizers[r] < 0.f || !std::isfinite(penalties[r]))
                throw std::invalid_argument("spike probe regularizers must be finite and nonnegative");
        }
        spike_probe_penalties_.upload(penalties, count);
        spike_probe_variants_ = count;
    }

    void init_frozen_thresholds(const float* checkpoint, size_t count) {
        if (!freeze_thresholds_ || frozen_thresholds_ready_ || !checkpoint || count != std::size_t(leak_offset_))
            throw std::invalid_argument("expected an unused LEAK model and a full module-threshold checkpoint");
        validate_parameters(checkpoint + parameters, checkpoint + leak_offset_,
                            full_shd::min_threshold, full_shd::max_threshold, "firing threshold");
        CUDA_CHECK(cudaMemcpy(weights_.get() + parameters, checkpoint + parameters,
                              (leak_offset_ - parameters) * sizeof(float), cudaMemcpyHostToDevice));
        frozen_thresholds_ready_ = true;
    }

    void init_adaptive_checkpoint(const float* values, size_t count) {
        const bool complete = lattice_ && count == std::size_t(weight_count_);
        if (!regional_ || !values || (count != std::size_t(legacy_count_) && !complete) || step_ != 0)
            throw std::invalid_argument("expected a compatible adaptive initialization checkpoint");
        validate_parameters(values, values + parameters, -std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max(), "initial recurrent/readout weights");
        validate_parameters(values + parameters, values + leak_offset_,
                            full_shd::min_threshold, full_shd::max_threshold, "firing threshold");
        validate_parameters(values + leak_offset_, values + legacy_count_,
                            full_shd::min_leak, full_shd::max_leak, "LEAK");
        if (complete) validate_adaptive_checkpoint(values);
        upload_native_masters(values, count);
        effective_ready_ = false;
        invalidate_inference_parameters();
    }
    // Reuse the original band_current kernel and its single FP16 conversion.
    // No resampling or scaling of the integer event counts before log1p.
    void set_input_scale(const float* original, size_t count, float scale) {
        if (!original || count != std::size_t(weight_count_) || !regional_ || continuous_ ||
            lattice_ || mode_ != Mode::Full || !std::isfinite(scale) || scale <= 0.f)
            throw std::invalid_argument("expected a full-adaptive checkpoint and positive input scale");
        std::array<float, bands> adjusted;
        for (int band = 0; band < bands; ++band) {
            adjusted[band] = scale * original[input_offset() + band];
            if (!std::isfinite(adjusted[band])) throw std::invalid_argument("nonfinite input coefficient");
        }
        CUDA_CHECK(cudaMemcpy(weights_.get() + input_offset(), adjusted.data(), bands * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    void restore(const float* values, size_t count) {
        if (!values || count != std::size_t(weight_count_)) throw std::invalid_argument("invalid checkpoint size");
        validate_parameters(values + parameters, values + leak_offset_,
                            full_shd::min_threshold, full_shd::max_threshold, "firing threshold");
        validate_parameters(values + leak_offset_, values + legacy_count_,
                            full_shd::min_leak, full_shd::max_leak, "LEAK");
        if (regional_) validate_adaptive_checkpoint(values);
        if (freeze_thresholds_ && frozen_thresholds_ready_) {
            std::vector<float> current(leak_offset_ - parameters);
            CUDA_CHECK(cudaMemcpy(current.data(), thresholds().master, current.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(values + parameters, current.data(), current.size() * sizeof(float)) != 0)
                throw std::invalid_argument("checkpoint changes frozen firing thresholds");
        }
        if (mode_ == Mode::Full) {
            upload_native_masters(values, count);
            effective_ready_ = false;
            frozen_thresholds_ready_ = freeze_thresholds_;
            invalidate_inference_parameters();
        } else {
            const int frozen = mode_ == Mode::Readout ? shape::parameters : parameters;
            std::vector<float> current(frozen);
            weights_.download(current.data(), current.size());
            if (std::memcmp(values, current.data(), current.size() * sizeof(float)) != 0)
                throw std::invalid_argument("checkpoint changes frozen weights");
            if (mode_ == Mode::Readout) {
                CUDA_CHECK(cudaMemcpy(weights_.get() + frozen, values + frozen,
                                      readout_parameters * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        reset_optimizer();
        beam_tick_origin_ = 0;
    }

    ~FullModel() { invalidate_inference_parameters(); }

private:
    void ensure_joint_board_head(const float* parent = nullptr) {
        if (!parent_projection_enabled_)
            throw std::invalid_argument("joint board reconstruction requires projected parent pulses");
        if (joint_decoder_weights_.get() && !parent) return;
        std::vector<float> weights(joint_board_parameters);
        std::mt19937 rng(model_seed_);
        std::normal_distribution<float> normal(0.f, 0.1f / std::sqrt(float(readout_width)));
        for (int channel = 0; channel < joint_board_channels; ++channel) {
            float* feature_weights = weights.data() + size_t(channel) * readout_width;
            if (parent && channel < beam_bands) {
                std::copy_n(parent + channel * board_head_width, board_head_width, feature_weights);
                weights[joint_board_weights + channel] = parent[board_head_weights + channel];
            } else {
                for (int feature = 0; feature < readout_width; ++feature) feature_weights[feature] = normal(rng);
            }
        }
        joint_decoder_weights_.upload(weights.data(), weights.size());
        joint_decoder_gradient_.resize(joint_board_parameters);
        joint_decoder_moment_.resize(joint_board_parameters);
        joint_decoder_variance_.resize(joint_board_parameters);
        joint_board_logits_.resize(size_t(beam_chunk_parents_) * joint_board_channels);
        joint_board_error_.resize(size_t(beam_chunk_parents_) * joint_board_channels);
        joint_board_feature_adjoint_.resize(size_t(beam_chunk_parents_) * readout_width);
        joint_board_loss_.resize(1);
        reset_joint_board_optimizer();
    }

    void reset_joint_board_optimizer() {
        joint_board_step_ = 0;
        joint_decoder_moment_.zero();
        joint_decoder_variance_.zero();
    }

    void joint_board_optimizer_step(int parents, float lr) {
        ++joint_board_step_;
        const float correction1 = 1.f / (1.f - std::pow(0.9f, joint_board_step_));
        const float correction2 = 1.f / (1.f - std::pow(0.999f, joint_board_step_));
        update_dense_head<joint_board_parameters><<<grid(joint_board_parameters), threads>>>(
            joint_decoder_weights_.get(), joint_decoder_gradient_.get(), joint_decoder_moment_.get(),
            joint_decoder_variance_.get(), 1.f / parents, lr, correction1, correction2);
    }

    void reconstruct_joint_boards(int parents, const uint8_t* boards, uint8_t* decoded, bool training) {
        constexpr float one = 1.f, zero = 0.f;
        const float* weights = joint_decoder_weights_.get();
        const float* features = features_.get();
        BLAS_CHECK(cublasSgemm(blas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, joint_board_channels, parents, readout_width,
            &one, weights, readout_width, features, readout_width, &zero, joint_board_logits_.get(), joint_board_channels));
        float* error = training ? joint_board_error_.get() : nullptr;
        reconstruct_beam_family<<<parents * beam_family_size, beam_size>>>(joint_board_logits_.get(),
            weights + joint_board_weights, boards, decoded, error, joint_board_loss_.get());
        if (!training) return;
        float* gradient = joint_decoder_gradient_.get();
        BLAS_CHECK(cublasSgemm(blas_.get(), CUBLAS_OP_N, CUBLAS_OP_T, readout_width, joint_board_channels, parents,
            &joint_board_weight, features, readout_width, error, joint_board_channels, &one, gradient, readout_width));
        joint_board_bias_gradient<<<grid(joint_board_channels), threads>>>(error, parents, gradient + joint_board_weights);
        BLAS_CHECK(cublasSgemm(blas_.get(), CUBLAS_OP_N, CUBLAS_OP_N, readout_width, parents, joint_board_channels,
            &joint_board_weight, weights, readout_width, error, joint_board_channels, &zero,
            joint_board_feature_adjoint_.get(), readout_width));
    }

    void ensure_board_head() {
        if (!parent_projection_enabled_)
            throw std::invalid_argument("board reconstruction requires the projected native parent-pulse model");
        if (board_weights_.get()) return;
        std::vector<float> weights(board_head_parameters);
        std::mt19937 rng(model_seed_);
        std::normal_distribution<float> normal(0.f, 0.1f / std::sqrt(float(board_head_width)));
        for (int i = 0; i < board_head_weights; ++i) weights[i] = normal(rng);
        board_gradient_.resize(board_head_parameters);
        board_moment_.resize(board_head_parameters);
        board_variance_.resize(board_head_parameters);
        board_logits_.resize(beam_bands);
        board_error_.resize(beam_bands);
        board_feature_adjoint_.resize(board_head_width);
        board_totals_.resize(1);
        reset_board_optimizer();
        board_weights_.upload(weights.data(), weights.size());
    }

    void reset_board_optimizer() {
        board_head_step_ = 0;
        board_moment_.zero();
        board_variance_.zero();
    }

    void reset_residual_optimizer() {
        residual_step_ = 0;
        residual_moment_.zero();
        residual_variance_.zero();
    }

    void residual_optimizer_step(int pending, float lr) {
        ++residual_step_;
        const float correction1 = 1.f / (1.f - std::pow(0.9f, residual_step_));
        const float correction2 = 1.f / (1.f - std::pow(0.999f, residual_step_));
        update_dense_head<residual_parameters><<<grid(residual_parameters), threads>>>(
            residual_weights_.get(), residual_gradient_.get(), residual_moment_.get(), residual_variance_.get(),
            1.f / pending, lr, correction1, correction2);
    }

    void forward_parent_residual() {
        constexpr float one = 1.f, zero = 0.f;
        const float* bias = residual_weights_.get() + residual_first_weights;
        BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, board_head_width, residual_hidden,
            &one, residual_weights_.get(), board_head_width, features_.get(), 1,
            &zero, residual_activation_.get(), 1));
        add_parent_residual<<<1, residual_hidden>>>(
            residual_activation_.get(), bias, bias + residual_hidden, logits_.get());
    }

    void accumulate_parent_residual_gradient() {
        constexpr float one = 1.f, zero = 0.f;
        const float* output_weights = residual_weights_.get() + residual_first_weights + residual_hidden;
        float* bias_gradient = residual_gradient_.get() + residual_first_weights;
        parent_residual_adjoint<<<1, residual_hidden>>>(residual_activation_.get(), output_weights, error_.get(),
            residual_hidden_adjoint_.get(), bias_gradient, bias_gradient + residual_hidden);
        BLAS_CHECK(cublasSger(blas_.get(), board_head_width, residual_hidden, &one,
            features_.get(), 1, residual_hidden_adjoint_.get(), 1, residual_gradient_.get(), board_head_width));
        BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_N, board_head_width, residual_hidden,
            &one, residual_weights_.get(), board_head_width, residual_hidden_adjoint_.get(), 1,
            &zero, residual_feature_adjoint_.get(), 1));
        early_regional_adjoint<true><<<grid(board_head_width), threads>>>(
            residual_feature_adjoint_.get(), regions_.get(), regional_error_.get());
    }

    template<class Distance>
    void accumulate_beam_distance_gradients(const Distance* distances, int parents, const float* readout,
                                            float* readout_gradient, bool parent_residual = false) {
        beam_loss<Distance><<<1, 1>>>(logits_.get(), readout + readout_width * classes,
            distances, parents, error_.get(), totals_.get());
        for (int p = 0; p < parents; ++p) {
            const float* error = error_.get() + p * classes;
            grad_readout<<<grid(readout_parameters), threads>>>(features_.get() + p * readout_width,
                                                                error, readout_gradient);
            grad_regions<0><<<grid(readout_width), threads>>>(readout, error, regions_.get(),
                regional_error_.get() + p * beam_ticks_ * shape::regions_count, beam_ticks_ / readout_bins);
        }
        if (parent_residual) accumulate_parent_residual_gradient();
    }

    void prepare_beam_states(const uint8_t* states, uint32_t count, bool reset) {
        if (!beam_ticks_ || !states || !count || count > std::numeric_limits<int>::max() / beam_size)
            throw std::invalid_argument("invalid beam parent window");
        const uint64_t stream_ticks = uint64_t(count) * beam_ticks_;
        if (stream_ticks > std::numeric_limits<unsigned>::max()
            || !full_shd::transport_ticks_valid(unsigned(stream_ticks), reset ? 0 : beam_tick_origin_))
            throw std::invalid_argument("beam stream is too long");
        for (size_t i = 0; i < size_t(count) * beam_size; ++i)
            if (states[i] >= beam_size) throw std::invalid_argument("beam state value outside range");
        if (reset) beam_tick_origin_ = 0;
        beam_states_.upload(states, size_t(count) * beam_size);
    }

    void prepare_beam(const uint8_t* states, uint32_t count, bool reset) {
        prepare_beam_states(states, count, reset);
        const int tape_ticks = beam_chunk_parents_ * beam_ticks_;
        tape_.resize(size_t(tape_ticks) * shape::neurons);
        external_.resize(size_t(tape_ticks) * shape::regions_count);
        final_v_.resize(shape::neurons);
        final_spikes_.resize(shape::neurons);
        resumed_voltage_.resize(shape::neurons);
        resumed_spikes_.resize(shape::neurons);
        stream_activity_.resize(shape::regions_count);
        initial_activity_.resize(shape::regions_count);
        relay_carry_.resize(full_shd::native_forward_relay_words());
        features_.resize(beam_chunk_parents_ * readout_width);
        logits_.resize(beam_chunk_parents_ * classes);
        error_.resize(beam_chunk_parents_ * classes);
        materialize();
    }

    BeamMetrics score_parent_pulses_fast(const uint8_t* states, uint32_t count, float* scores,
                                        float* prefixes = nullptr, float* pooled = nullptr) {
        prepare_beam_states(states, count, true);
        materialize();
        const size_t score_count = size_t(count) * beam_moves;
        const size_t feature_count = size_t(count) * readout_width;
        if (pooled) beam_features_.resize(feature_count);
        else beam_scores_.resize(score_count);
        if (prefixes) beam_prefix_scores_.resize(size_t(count) * readout_bins);
        const std::lock_guard<std::mutex> lock(constant_mutex_);
        prepare_inference_parameters();
        const auto start = std::chrono::steady_clock::now();
        const float* readout_bias = weights_.get() + shape::parameters + readout_width * classes;
        for (uint32_t parent = 0; parent < count; ++parent) {
            const size_t board_offset = size_t(parent) * beam_size;
            stamp_projected_parents(beam_states_.get() + board_offset, 1);
            // The native inference launch clears mailboxes and initializes voltages and adaptation.
            CUDA_CHECK(full_shd::native_inference(native_weights(), plan_.get(), boxes_.get(), beam_ticks_,
                external_.get(), inference_counts_.get(), threshold_access_, inference_thresholds_.get(),
                leak_access_, inference_leaks_.get(), nullptr, regional_));
            float* normalized = pooled ? beam_features_.get() + size_t(parent) * readout_width : features_.get();
            CUDA_CHECK(full_shd::normalize_inference_counts(inference_counts_.get(), regions_.get(),
                                                           beam_ticks_, readout_gain, normalized));
            if (!pooled) {
                score_beam_features(normalized, 1);
                if (residual_weights_.get()) forward_parent_residual();
                unpack_beam_scores<<<1, beam_moves>>>(logits_.get(), readout_bias,
                    1, beam_scores_.get() + size_t(parent) * beam_moves);
                if (prefixes)
                    beam_affine_prefixes<<<readout_bins, threads>>>(normalized, weights_.get() + shape::parameters,
                        beam_scores_.get() + size_t(parent) * beam_moves,
                        beam_prefix_scores_.get() + size_t(parent) * readout_bins);
            }
            receipt_parent_pulse(states + board_offset);
        }
        if (pooled) beam_features_.download(pooled, feature_count);
        else if (prefixes) beam_prefix_scores_.download(prefixes, size_t(count) * readout_bins);
        else download_parent_scores(scores, score_count);
        return {0., std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), count, 0};
    }

    void download_parent_scores(float* scores, size_t count) {
        beam_scores_.download(scores, count);
        if (!std::all_of(scores, scores + count, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("non-finite parent-pulse score");
    }

    void upload_frontier_head(const float* head, size_t count = frontier_head_params) {
        if (frontier_host_head_.size() == count && std::memcmp(frontier_host_head_.data(), head,
                                                count * sizeof(float)) == 0) return;
        if (!std::all_of(head, head + count, [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("non-finite frontier affine head");
        frontier_head_.upload(head, count);
        frontier_host_head_.assign(head, head + count);
    }

    void stamp_projected_parents(const uint8_t* states, int parents) {
        const int drives = parents * shape::regions_count;
        make_parent_projection<<<grid(drives), threads>>>(states, projection_weights_.get(), parents,
                                                          projection_drive_.get());
        stamp_parent_projection<beam_parent_pulse_window><<<grid(beam_parent_pulse_window * drives), threads>>>(
            projection_drive_.get(), parents, external_.get());
    }

    void stamp_projected_frontier(int slots) {
        make_frontier_projection<<<grid(shape::regions_count), threads>>>(
            beam_states_.get(), projection_weights_.get(), slots, projection_drive_.get());
        stamp_parent_projection<frontier_window_ticks><<<grid(frontier_window_ticks * shape::regions_count), threads>>>(
            projection_drive_.get(), 1, external_.get());
    }

    void score_beam_features(const float* pooled, int parents, int heads = beam_moves) {
        constexpr float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasSgemm(blas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, heads, parents, readout_width,
            &one, weights_.get() + shape::parameters, readout_width, pooled, readout_width,
            &zero, logits_.get(), classes));
    }

    full_shd::DetachedBoundary forward_parent_pulse(const uint8_t* states, uint32_t parent, bool training) {
        // Starting at tick zero discards neuron, regional and relay state and clears the mailboxes.
        beam_tick_origin_ = 0;
        const auto initial = forward_beam(parent, 1, training, nullptr, true, true);
        if (residual_weights_.get()) forward_parent_residual();
        if (initial.voltage || initial.spikes || initial.activity)
            throw std::logic_error("parent-pulse forward resumed a previous parent");
        receipt_parent_pulse(states + size_t(parent) * beam_size);
        return initial;
    }

    void receipt_parent_pulse(const uint8_t* board) {
        if (!parent_pulse_input_verified_) verify_parent_pulse_input(board);
        ++parent_pulse_receipt_.clean_parent_forwards;
    }

    void verify_parent_pulse_input(const uint8_t* board) {
        std::vector<half> current(size_t(beam_parent_pulse_window) * shape::regions_count);
        external_.download(current.data(), current.size());
        std::vector<float> expected(shape::regions_count);
        if (parent_projection_enabled_) {
            std::vector<float> weights(beam_projection_count);
            projection_weights_.download(weights.data(), weights.size());
            for (int position = 0; position < beam_size; ++position) {
                const int event = position * beam_size + board[position];
                for (int roi = 0; roi < shape::regions_count; ++roi)
                    expected[roi] += weights[event * shape::regions_count + roi];
            }
            for (float& value : expected) value = __half2float(__float2half_rn(value));
        } else {
            float gains[beam_bands];
            CUDA_CHECK(cudaMemcpy(gains, weights_.get() + input_offset(), sizeof(gains), cudaMemcpyDeviceToHost));
            for (int position = 0; position < beam_size; ++position) {
                const int band = position * beam_size + board[position];
                expected[band * shape::regions_count / bands] = __half2float(__float2half_rn(gains[band]));
            }
        }
        BeamParentPulseReceipt receipt{};
        receipt.clean_parent_forwards = parent_pulse_receipt_.clean_parent_forwards;
        for (int tick = 0; tick < beam_parent_pulse_window; ++tick) {
            const bool pulse = tick % beam_parent_pulse_interval == 0;
            uint32_t active = 0;
            for (int roi = 0; roi < shape::regions_count; ++roi) {
                const float actual = __half2float(current[size_t(tick) * shape::regions_count + roi]);
                if (actual != (pulse ? expected[roi] : 0.f))
                    throw std::runtime_error("parent-pulse input differs from the board or silence");
                active += actual != 0.f;
            }
            receipt.pulse_ticks += active != 0;
            receipt.silent_ticks += active == 0;
            if (tick == 0) receipt.active_regions_per_pulse = active;
        }
        parent_pulse_receipt_ = receipt;
        parent_pulse_input_verified_ = true;
    }

    full_shd::DetachedBoundary forward_beam(uint32_t first, int parents, bool training,
                                            float* output_features = nullptr, bool pool = true,
                                            bool parent_pulses = false, bool trace_transport = false) {
        const bool resume = beam_tick_origin_ != 0;
        if (resume && beam_parent_stream_active_ != trace_transport)
            throw std::invalid_argument("switching beam stream APIs requires a reset");
        float* output_voltage = beam_write_resumed_ ? resumed_voltage_.get() : final_v_.get();
        uint32_t* output_spikes = beam_write_resumed_ ? resumed_spikes_.get() : final_spikes_.get();
        const float* previous_voltage = beam_write_resumed_ ? final_v_.get() : resumed_voltage_.get();
        const uint32_t* previous_spikes = beam_write_resumed_ ? final_spikes_.get() : resumed_spikes_.get();
        if (resume && training)
            CUDA_CHECK(cudaMemcpyAsync(initial_activity_.get(), stream_activity_.get(),
                                       shape::regions_count * sizeof(half), cudaMemcpyDeviceToDevice));
        const full_shd::ForwardCarry carry{resume ? previous_voltage : nullptr, resume ? previous_spikes : nullptr,
                                           stream_activity_.get(), relay_carry_.get()};
        const full_shd::DetachedBoundary initial{
            carry.previous_voltage, carry.previous_spikes, resume && training ? initial_activity_.get() : nullptr};
        const int frames = parents * beam_ticks_;
        const uint8_t* states = beam_states_.get() + first * beam_size;
        const float* input_gains = weights_.get() + input_offset();
        if (parent_pulses && parent_projection_enabled_) {
            stamp_projected_parents(states, parents);
        } else if (parent_pulses)
            beam_current<true><<<grid(frames * shape::regions_count), threads>>>(
                states, parents, beam_ticks_, input_gains, external_.get());
        else
            beam_current<false><<<grid(frames * shape::regions_count), threads>>>(
                states, parents, beam_ticks_, input_gains, external_.get());
        const auto forward = beam_weights_ == BeamWeights::Native
            ? full_shd::native_forward : full_shd::native_forward_fp32;
        const float* local_weights = beam_weights_ == BeamWeights::FloatMaster ? weights_.get() : native_weights();
        CUDA_CHECK(forward(local_weights, plan_.get(), boxes_.get(), output_voltage,
            output_spikes, frames, external_.get(), tape_.get(), nullptr, thresholds(), leaks(), dynamics(),
            training ? dynamics_tape() : full_shd::DynamicsTape{},
            training || trace_transport ? transport(beam_tick_origin_) : full_shd::FullTransport{}, carry));
        if (pool) {
            float* pooled = output_features ? output_features : features_.get();
            pool_spikes<true, 0><<<dim3(readout_width, parents), threads>>>(tape_.get(), regions_.get(), pooled,
                                                                             thresholds(), beam_ticks_ / readout_bins);
            if (!output_features) score_beam_features(pooled, parents);
        }
        beam_write_resumed_ = !beam_write_resumed_;
        beam_parent_stream_active_ = trace_transport;
        beam_tick_origin_ += frames;
        return initial;
    }

    void infer_stream(const Dataset& set, uint32_t count, const float* readout, full_shd::InferenceEvents events) {
        const int stream_ticks = static_cast<int>(count) * ticks;
        if constexpr (auditory_pair_stream) {
            make_stream_auditory_pairs<<<grid(stream_ticks / 2 * bands), threads>>>(
                set.frames.get(), stream_order_.get(), count, weights_.get() + input_offset(),
                reinterpret_cast<half2*>(external_.get()));
        } else {
            make_stream_current<<<grid(stream_ticks * shape::regions_count), threads>>>(
                set.frames.get(), stream_order_.get(), count, weights_.get() + input_offset(), external_.get());
        }
        CUDA_CHECK(full_shd::native_inference(native_weights(), plan_.get(), boxes_.get(), stream_ticks,
                                             external_.get(), inference_counts_.get(), threshold_access_,
                                             inference_thresholds_.get(), leak_access_, inference_leaks_.get(),
                                             nullptr, regional_, events));
        CUDA_CHECK(full_shd::normalize_inference_counts(inference_counts_.get(), regions_.get(),
                                                       stream_ticks, readout_gain, features_.get()));
        constexpr float one = 1.f, zero = 0.f;
        BLAS_CHECK(cublasSgemm(blas_.get(), CUBLAS_OP_T, CUBLAS_OP_N, classes, count, readout_width,
                               &one, readout, readout_width, features_.get(), readout_width,
                               &zero, logits_.get(), classes));
        stream_loss<<<1, threads>>>(logits_.get(), readout + readout_width * classes,
                                    set.labels.get(), stream_order_.get(), count, totals_.get());
        CUDA_CHECK(cudaGetLastError());
    }

    void train_stream(const Dataset& set, const uint32_t* indices, uint32_t count, float lr,
                      const full_shd::BackwardLayout& layout, const float* readout, float* readout_gradient,
                      std::chrono::steady_clock::time_point start) {
        float* output_voltage = final_v_.get();
        uint32_t* output_spikes = final_spikes_.get();
        float* previous_voltage = resumed_voltage_.get();
        uint32_t* previous_spikes = resumed_spikes_.get();
        int pending = 0;
        for (uint32_t first = 0; first < count;) {
            const int clips = std::min({stream_backprop_clips, batch_ - pending, static_cast<int>(count - first)});
            const int chunk_ticks = clips * ticks;
            const unsigned tick_origin = first * ticks;
            const bool resume = first != 0;
            if (resume)
                CUDA_CHECK(cudaMemcpyAsync(initial_activity_.get(), stream_activity_.get(),
                                            shape::regions_count * sizeof(half), cudaMemcpyDeviceToDevice));
            const full_shd::ForwardCarry carry{
                resume ? previous_voltage : nullptr, resume ? previous_spikes : nullptr,
                stream_activity_.get(), relay_carry_.get()};
            const full_shd::DetachedBoundary initial{
                carry.previous_voltage, carry.previous_spikes, resume ? initial_activity_.get() : nullptr};
            make_stream_current<<<grid(chunk_ticks * shape::regions_count), threads>>>(
                set.frames.get(), stream_order_.get() + first, clips, weights_.get() + input_offset(), external_.get());
            CUDA_CHECK(full_shd::native_forward(native_weights(), plan_.get(), boxes_.get(), output_voltage,
                                               output_spikes, chunk_ticks, external_.get(), tape_.get(),
                                               nullptr, thresholds(), leaks(), dynamics(), dynamics_tape(),
                                               transport(tick_origin), carry));
            if (first <= stream_backprop_clips)
                check_tape<<<grid(shape::neurons), threads>>>(
                    tape_.get() + std::size_t(chunk_ticks - ticks) * shape::neurons,
                    output_spikes, totals_.get(), thresholds());
            for (int clip = 0; clip < clips; ++clip) {
                const int local_tick = clip * ticks;
                const uint32_t row = indices[first + clip];
                pool_spikes<true><<<readout_width, threads>>>(
                    tape_.get() + std::size_t(local_tick) * shape::neurons, regions_.get(), features_.get(), thresholds(), 0);
                constexpr float one = 1.f, zero = 0.f;
                BLAS_CHECK(cublasSgemv(blas_.get(), CUBLAS_OP_T, readout_width, classes, &one, readout,
                                       readout_width, features_.get(), 1, &zero, logits_.get(), 1));
                loss<<<1, 1>>>(logits_.get(), readout + readout_width * classes, set.labels.get(),
                               row, error_.get(), totals_.get());
                grad_readout<<<grid(readout_parameters), threads>>>(features_.get(), error_.get(), readout_gradient);
                grad_regions<><<<grid(readout_width), threads>>>(readout, error_.get(), regions_.get(),
                                                               regional_error_.get() + local_tick * shape::regions_count, 0);
            }
            backward_adaptive(layout, chunk_ticks, tick_origin, initial);
            for (int clip = 0; clip < clips; ++clip)
                input_gradient<<<bands, threads>>>(set.frames.get(), indices[first + clip],
                    current_adjoint_.get() + clip * ticks * shape::regions_count, gradient_.get() + input_offset());
            std::swap(previous_voltage, output_voltage);
            std::swap(previous_spikes, output_spikes);
            pending += clips;
            const uint32_t done = first + clips;
            if (pending == batch_ || done == count) {
                optimizer_step(true, pending, lr);
                pending = 0;
            }
            if (!first || done / report_interval != first / report_interval) {
                Totals progress{};
                totals_.download(&progress, 1);
                validate(progress);
                std::fprintf(stderr, "train %u/%u loss=%.5f acc=%.4f elapsed=%.3fs\n", done, count,
                    progress.loss / done, double(progress.correct) / done,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                std::fflush(stderr);
            }
            first = done;
        }
    }

    void optimizer_step(bool train_local, int pending, float lr, float readout_weight_scale = 1.f) {
        ++step_;
        const float correction1 = 1.f / (1.f - std::pow(0.9f, step_));
        const float correction2 = 1.f / (1.f - std::pow(0.999f, step_));
        if (train_local) {
            if (train_thresholds())
                CUDA_CHECK(full_shd::reduce_threshold_gradients(threshold_partials_.get(),
                                                               gradient_.get() + parameters, threshold_mode_));
            if (adaptive_leak())
                CUDA_CHECK(full_shd::reduce_leak_gradients(leak_partials_.get(), gradient_.get() + leak_offset_, leak_mode_));
            if (regional_ && !lattice_)
                quant_step_gradient<<<quant_parameters, threads>>>(weights_.get(), weights_.get() + quant_offset(),
                    gradient_.get(), gradient_.get() + quant_offset());
            update<true><<<grid(weight_count_), threads>>>(weights_.get(), gradient_.get(), moment_.get(), variance_.get(),
                changed_.get(), weight_count_, leak_offset_, freeze_thresholds_, 1.f / pending, lr,
                correction1, correction2, legacy_count_, lattice_, readout_weight_scale);
            effective_ready_ = false;
            if (parent_fast_inference_) invalidate_inference_parameters();
            materialize();
        } else {
            update<false><<<grid(readout_parameters), threads>>>(weights_.get(), gradient_.get(), moment_.get(), variance_.get(),
                nullptr, readout_parameters, parameters, false, 1.f / pending, lr, correction1, correction2,
                parameters, false, readout_weight_scale);
        }
    }

    void reset_projection_optimizer() {
        projection_step_ = 0;
        projection_moment_.zero();
        projection_variance_.zero();
    }

    void projection_optimizer_step(int pending, float lr) {
        ++projection_step_;
        const float correction1 = 1.f / (1.f - std::pow(0.9f, projection_step_));
        const float correction2 = 1.f / (1.f - std::pow(0.999f, projection_step_));
        update_parent_projection<<<grid(beam_projection_count), threads>>>(
            projection_weights_.get(), projection_gradient_.get(), projection_moment_.get(),
            projection_variance_.get(), 1.f / pending, lr, correction1, correction2);
    }

    int input_offset() const { return legacy_count_ + region_parameters; }
    int quant_offset() const { return input_offset() + bands; }
    int edge_offset() const { return quant_offset() + quant_parameters; }
    full_shd::RegionDynamics dynamics() const {
        if (!regional_) return {};
        const float* first = weights_.get() + legacy_count_;
        return {first, first + shape::regions_count, first + 2 * shape::regions_count, first + 3 * shape::regions_count};
    }
    full_shd::DynamicsTape dynamics_tape() const {
        return {adaptation_tape_.get(), incoming_tape_.get(), portal_count_tape_.get()};
    }
    full_shd::FullTransport transport(unsigned tick_origin = 0) const {
        return {published_masks_.get(), observed_routes_.get(), tick_origin};
    }
    const float* native_weights() const { return regional_ ? effective_weights_.get() : weights_.get(); }

    void upload_native_masters(const float* values, size_t count) {
        if (!lattice_) {
            weights_.upload(values, count);
            return;
        }
        validate_parameters(values, values + parameters, -std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max(), "recurrent/readout weights");
        std::vector<float> bounded(values, values + count);
        for (int i = 0; i < shape::parameters; ++i) {
            const float limit = full_shd::lattice_slot_bound(i % shape::slab_stride) * full_shd::lattice_step;
            bounded[i] = std::clamp(bounded[i], -limit, limit);
        }
        if (count == std::size_t(weight_count_))
            std::fill_n(bounded.begin() + quant_offset(), quant_parameters, full_shd::lattice_step);
        weights_.upload(bounded.data(), count);
    }

    void audit_lattice_weights() {
        if (lattice_audited_) return;
        std::vector<float> values(shape::parameters);
        effective_weights_.download(values.data(), values.size());
        size_t synapses = 0, biases = 0, inactive = 0;
        for (int i = 0; i < shape::parameters; ++i) {
            const int limit = full_shd::lattice_slot_bound(i % shape::slab_stride);
            const float units = values[i] * full_shd::lattice_denominator;
            const bool active_synapse = limit == full_shd::lattice_synapse_units;
            if (!std::isfinite(units) || units != std::trunc(units) || std::fabs(units) > limit
                || (active_synapse && units == 0.f))
                throw std::runtime_error("invalid materialized lattice operand at slot " + std::to_string(i));
            if (active_synapse) ++synapses;
            else if (limit == full_shd::lattice_bias_units) ++biases;
            else ++inactive;
        }
        std::fprintf(stderr, "native_lattice_verified step=1/%d synapses=%zu synapse_abs_units=1..%d "
                     "biases=%zu bias_abs_units=0..%d inactive=%zu\n",
                     full_shd::lattice_denominator, synapses, full_shd::lattice_synapse_units,
                     biases, full_shd::lattice_bias_units, inactive);
        lattice_audited_ = true;
    }

    void materialize() {
        if (!regional_ || effective_ready_) return;
        if (lattice_) {
            quantize_lattice_native<<<grid(shape::parameters), threads>>>(weights_.get(), effective_weights_.get());
            lattice_audited_ = false;
        } else {
            quantize_native<<<grid(shape::parameters), threads>>>(weights_.get(), weights_.get() + quant_offset(),
                                                                 effective_weights_.get());
        }
        CUDA_CHECK(full_shd::encode_transport(transport_regions_.get(), transport_edges_.get(), weights_.get() + edge_offset(), plan_.get()));
        effective_ready_ = true;
    }
    void backward_adaptive(const full_shd::BackwardLayout& layout, int frames = ticks, unsigned tick_origin = 0,
                           full_shd::DetachedBoundary initial = {}, bool train_weights = true, int tape_offset=0,
                           bool credit_sender=true) {
        auto dt=dynamics_tape();
        auto tr=transport(tick_origin);
        const auto* pre=tape_.get()+size_t(tape_offset)*shape::neurons;
        if (tape_offset) {
            const size_t base=size_t(tape_offset)*shape::regions_count;
            dt.adaptation+=base; dt.incoming+=base; dt.portal_count+=base;
            tr.published_masks+=full_shd::transport_mask_words(tape_offset);
            tr.observed+=full_shd::transport_observation_words(tape_offset);
        }
        full_shd::RegionalAdjoints view{regions_.get(), dynamics(), dt,
                                      current_adjoint_.get(), activity_adjoint_.get(), nullptr, nullptr, initial};
        // In local mode the incoming spike counts are observed inputs. Still
        // differentiate the receiving dynamics and the incoming edge weights.
#ifdef SHD_FLOW
        if (credit_sender && !std::getenv("SHD_LOCAL_CREDIT")) {
            view.routes=transport_regions_.get();view.edges=transport_edges_.get();
            view.plan=plan_.get();view.trace=tr;
            view.pending=flow_.get();view.cursor=view.pending+frames*shape::regions_count;
            view.active=view.cursor+shape::regions_count;view.remaining=view.active+shape::regions_count;
            view.remote=view.credit=portal_adjoint_.get();
        } else
#endif
        if (credit_sender) {
            CUDA_CHECK(full_shd::backward_regional(layout, pre, regional_error_.get(), native_weights(), delta_.get(),
                                                   nullptr, frames, loss_scale, thresholds(), nullptr, leaks(), nullptr, view));
            train_profile_.mark(6);
            CUDA_CHECK(full_shd::transport_credit(transport_regions_.get(), transport_edges_.get(), plan_.get(), tr,
                                                  current_adjoint_.get(), dynamics().incoming_gain, frames, loss_scale,
                                                  portal_adjoint_.get(), nullptr));
            train_profile_.mark(7);
            view.remote = portal_adjoint_.get();
        }
        if (train_weights) view.gradient = gradient_.get() + legacy_count_;
        CUDA_CHECK(full_shd::backward_regional(layout, pre, regional_error_.get(), native_weights(), delta_.get(),
            train_weights ? gradient_.get() : nullptr, frames, loss_scale, thresholds(),
            train_weights ? threshold_partials_.get() : nullptr, leaks(),
            train_weights ? leak_partials_.get() : nullptr, view));
        train_profile_.mark(8);
        if (train_weights)
            CUDA_CHECK(full_shd::transport_credit(transport_regions_.get(), transport_edges_.get(), plan_.get(), tr,
                current_adjoint_.get(), dynamics().incoming_gain, frames, loss_scale, nullptr,
                gradient_.get() + edge_offset()));
        train_profile_.mark(9);
    }
    void validate_adaptive_checkpoint(const float* values) const {
        const float* r = values + legacy_count_;
        const int n = shape::regions_count;
        validate_parameters(r, r + n, 0.f, 1.f, "reset mix");
        validate_parameters(r + n, r + 2*n, 0.f, 2.f, "adaptation strength");
        validate_parameters(r + 2*n, r + 3*n, 0.f, full_shd::max_leak, "adaptation decay");
        validate_parameters(r + 3*n, r + 4*n, 0.125f, 4.f, "incoming gain");
        validate_parameters(values + input_offset(), values + quant_offset(), 0.f, 2.f, "input gain");
        validate_parameters(values + quant_offset(), values + edge_offset(), quant_min, quant_max, "quantization step");
        validate_parameters(values + edge_offset(), values + weight_count_, 0.25f, 8.f, "route coefficient");
    }
    bool adaptive_threshold() const { return threshold_mode_ != full_shd::ThresholdMode::Fixed; }
    bool train_thresholds() const { return adaptive_threshold() && !freeze_thresholds_; }
    bool adaptive_leak() const { return leak_mode_ != full_shd::LeakMode::Fixed; }
    bool uses_constant() const {
        return threshold_access_ == full_shd::ThresholdAccess::Constant || leak_access_ == full_shd::LeakAccess::Constant;
    }
    // Caller holds constant_mutex_ whenever the selected kernel reads the symbol banks.
    void prepare_inference_parameters() {
        if (!inference_ready_) {
            CUDA_CHECK(full_shd::configure_native_inference(threshold_access_, leak_access_, regional_));
            inference_counts_.resize(readout_width);
            if (adaptive_threshold()) inference_thresholds_.resize(full_shd::threshold_modules);
            if (adaptive_leak()) inference_leaks_.resize(full_shd::threshold_modules);
            if (regional_) inference_dynamics_.resize(full_shd::regional_dynamics_halves);
            inference_ready_ = true;
        }
        if (!packed_parameters_ready_) {
            if (adaptive_threshold())
                CUDA_CHECK(full_shd::prepare_inference_thresholds(thresholds().master, threshold_mode_,
                                                                 inference_thresholds_.get()));
            if (adaptive_leak())
                CUDA_CHECK(full_shd::prepare_inference_leaks(leaks().master, leak_mode_, inference_leaks_.get()));
            if (regional_)
                CUDA_CHECK(full_shd::prepare_inference_dynamics(dynamics(), inference_dynamics_.get()));
            packed_parameters_ready_ = true;
        }
        if (uses_constant() && constant_owner_ != this) {
            constant_owner_ = nullptr;
            CUDA_CHECK(full_shd::upload_inference_constant_parameters(
                threshold_access_ == full_shd::ThresholdAccess::Constant ? inference_thresholds_.get() : nullptr,
                leak_access_ == full_shd::LeakAccess::Constant ? inference_leaks_.get() : nullptr, regional_));
            if (regional_)
                CUDA_CHECK(full_shd::upload_inference_constant_dynamics(inference_dynamics_.get()));
            constant_owner_ = this;
        }
    }
    full_shd::Thresholds thresholds() const {
        return {threshold_mode_, adaptive_threshold() ? weights_.get() + parameters : nullptr};
    }
    full_shd::Leaks leaks() const {
        return {leak_mode_, adaptive_leak() ? weights_.get() + leak_offset_ : nullptr};
    }
    void invalidate_inference_parameters() {
        packed_parameters_ready_ = false;
        if (uses_constant()) {
            const std::lock_guard<std::mutex> lock(constant_mutex_);
            if (constant_owner_ == this) constant_owner_ = nullptr;
        }
    }
    void report_parameters(const char* name, int offset, int count, float init) const {
        std::vector<float> values(count);
        CUDA_CHECK(cudaMemcpy(values.data(), weights_.get() + offset, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const auto limits = std::minmax_element(values.begin(), values.end());
        const auto moved = values.size() - std::count(values.begin(), values.end(), init);
        std::fprintf(stderr, "%s=%zu moved_from_init=%zu min=%.8g max=%.8g\n",
                     name, values.size(), moved, *limits.first, *limits.second);
    }
    static void validate_parameters(const float* begin, const float* end, float minimum, float maximum, const char* name) {
        for (auto p = begin; p != end; ++p)
            if (!std::isfinite(*p) || *p < minimum || *p > maximum)
                throw std::invalid_argument(std::string("checkpoint has invalid ") + name);
    }
    static void validate(Totals totals) {
        if (!std::isfinite(totals.loss) || totals.tape_errors)
            throw std::runtime_error("non-finite loss or native final spike does not match voltage trace");
    }
    void reset_optimizer() {
        if (mode_ != Mode::Random) {
            moment_.zero();
            variance_.zero();
        }
        step_ = 0;
    }

    Mode mode_;
    full_shd::ThresholdMode threshold_mode_;
    full_shd::ThresholdAccess threshold_access_;
    full_shd::LeakMode leak_mode_;
    full_shd::LeakAccess leak_access_;
    bool freeze_thresholds_;
    bool regional_;
    bool continuous_;
    bool lattice_;
    bool lattice_audited_ = false;
    int leak_offset_;
    int legacy_count_;
    int weight_count_;
    int batch_;
    int beam_ticks_;
    int beam_chunk_parents_;
    BeamWeights beam_weights_;
    uint32_t model_seed_;
    bool beam_write_resumed_ = false;
    unsigned beam_tick_origin_ = 0;
    bool beam_parent_stream_active_ = false;
    BeamParentPulseReceipt parent_pulse_receipt_{};
    bool parent_pulse_input_verified_ = false;
    bool parent_projection_enabled_ = false;
    bool parent_fast_inference_ = false;
    int projection_step_ = 0;
    int step_ = 0;
    bool inference_ready_ = false;
    bool packed_parameters_ready_ = false;
    unsigned hybrid_pending_ = 0, hybrid_batch_size_ = 0;
    float hybrid_batch_lr_ = 0;
    bool frozen_thresholds_ready_ = false;
    bool effective_ready_ = false;
    inline static std::mutex constant_mutex_;
    inline static const FullModel* constant_owner_ = nullptr;
    Blas blas_;
    Event recurrent_begin_, recurrent_end_;
    double last_recurrent_seconds_ = 0.;
    Dataset data_[2];
    Device<shape::Region> regions_;
    Device<shape::TensorTile> tiles_;
    Device<shape::CudaPair> pairs_;
    Device<uint16_t> roi_;
    Device<full_shd::TensorTargets> targets_;
    Device<full_shd::TransportRegion> transport_regions_;
    Device<full_shd::TransportEdge> transport_edges_;
    Device<uint32_t> plan_, boxes_{full_shd::native_mailbox_words()}, final_spikes_, inference_counts_, parent_signed_counts_;
    Device<uint32_t> observed_routes_, published_masks_;
    Device<uint32_t> stream_order_, resumed_spikes_, relay_carry_;
    Device<float> weights_, gradient_, moment_, variance_;
    Device<float> current_adjoint_, activity_adjoint_, portal_adjoint_, effective_weights_;
#ifdef SHD_FLOW
    Device<int> flow_;
#endif
    Device<float> threshold_partials_, leak_partials_;
    Device<float> final_v_, regional_error_;
    Device<float> resumed_voltage_;
    Device<float> features_{readout_width}, logits_{classes}, error_{classes};
    Device<half> external_{ticks * shape::regions_count};
    Device<half> tape_, delta_;
    Device<half> stream_activity_, initial_activity_;
    Device<half> inference_thresholds_, inference_leaks_, inference_dynamics_, adaptation_tape_, incoming_tape_;
    Device<uint8_t> changed_, portal_count_tape_;
    Device<uint8_t> beam_states_, beam_distances_;
    Device<float> beam_float_distances_;
    Device<float> beam_scores_, beam_features_, beam_prefix_scores_;
    Device<float> hybrid_drive_, hybrid_pooled_;
    Device<float> cube_input_, cube_head_, cube_output_;
    int cube_copies_ = 1;
    bool cube_queue_ = false;
    CubeProfile cube_profile_;
    bool cube_timing_ = false;
    size_t hybrid_completed_ = 0;
    bool hybrid_active_ = false, hybrid_write_resumed_ = false, hybrid_record_gradient_ = false;
    Device<float> frontier_head_;
    std::vector<float> frontier_host_head_;
    Device<half> projection_drive_;
    Device<float> projection_weights_, projection_gradient_, projection_moment_, projection_variance_;
    int residual_step_ = 0;
    Device<float> residual_weights_, residual_gradient_, residual_moment_, residual_variance_;
    Device<float> residual_activation_, residual_hidden_adjoint_, residual_feature_adjoint_;
    int board_head_step_ = 0;
    Device<float> board_weights_, board_gradient_, board_moment_, board_variance_;
    Device<float> board_logits_, board_error_, board_feature_adjoint_;
    Device<BoardTotals> board_totals_;
    int joint_board_step_ = 0;
    Device<float> joint_decoder_weights_, joint_decoder_gradient_, joint_decoder_moment_, joint_decoder_variance_;
    Device<float> joint_board_logits_, joint_board_error_, joint_board_feature_adjoint_;
    Device<double> joint_board_loss_;
    Device<uint8_t> joint_target_boards_, joint_decoded_boards_;
    Device<float> joint_bellman_upper_;
    Device<float> joint_ranking_targets_;
    uint32_t spike_probe_triples_ = 0;
    int spike_probe_variants_ = 0;
    Device<uint32_t> spike_probe_mixed_;
    Device<uint8_t> spike_probe_keep_;
    Device<float> spike_probe_covariance_, spike_probe_targets_, spike_probe_penalties_;
    Device<float> spike_probe_score_tiles_, spike_probe_scores_;
    Device<Totals> totals_{1};
};

template<class T, class Call> T guarded(T error, Call&& call) {
    last_error.clear();
    try { return call(); }
    catch (const std::exception& ex) { last_error = ex.what(); }
    return error;
}

FullModel& model(void* handle) {
    if (!handle) throw std::invalid_argument("missing full training context");
    return *static_cast<FullModel*>(handle);
}
}  // namespace

extern "C" void* shd_create(const char* name, int hidden, int steps, int features,
                            int output_classes, int batch, uint32_t seed) {
    return guarded<void*>(nullptr, [&]() -> void* {
        if (hidden != shape::neurons || steps != ticks || features != bands || output_classes != classes || batch < 1)
            throw std::invalid_argument("expected full model on 1,059,840 neurons and a 100 × 140 SHD input");
        return new FullModel(parse_mode(name), batch, seed);
    });
}
extern "C" int shd_upload(void* handle, const uint8_t* frames, const uint8_t* labels, uint32_t count, int split) {
    return guarded(1, [&] { model(handle).upload(frames, labels, count, split); return 0; });
}
extern "C" int shd_epoch(void* handle, int split, const uint32_t* indices, uint32_t count,
                         int training, float lr, ShdMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing epoch output");
        *output = model(handle).epoch(split, indices, count, training != 0, lr);
        return 0;
    });
}
extern "C" int shd_infer(void* handle, int split, const uint32_t* indices, uint32_t count,
                         ShdMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing inference output");
        *output = model(handle).epoch(split, indices, count, false, 0.f, true);
        return 0;
    });
}

extern "C" int shd_last_inference_kernel_seconds(void* handle, double* out) {
    return guarded(1, [&] {
        if (!out) throw std::invalid_argument("missing kernel time output");
        *out = model(handle).last_recurrent_seconds();
        if (!(*out > 0.)) throw std::runtime_error("recurrent kernel has no recorded time");
        return 0;
    });
}
extern "C" size_t shd_weights(void* handle, float* values, size_t capacity) {
    return guarded<size_t>(0, [&] { return model(handle).weights(values, capacity); });
}
extern "C" int shd_restore(void* handle, const float* weights, size_t count) {
    return guarded(1, [&] { model(handle).restore(weights, count); return 0; });
}
extern "C" int shd_set_input_scale(void* handle, const float* weights, size_t count, float scale) {
    return guarded(1, [&] { model(handle).set_input_scale(weights, count, scale); return 0; });
}
extern "C" int shd_init_frozen_thresholds(void* handle, const float* checkpoint, size_t count) {
    return guarded(1, [&] { model(handle).init_frozen_thresholds(checkpoint, count); return 0; });
}
extern "C" int shd_init_adaptive_checkpoint(void* handle, const float* checkpoint, size_t count) {
    return guarded(1, [&] { model(handle).init_adaptive_checkpoint(checkpoint, count); return 0; });
}
extern "C" const char* shd_error() { return last_error.c_str(); }
extern "C" void shd_destroy(void* handle) { delete static_cast<FullModel*>(handle); }

extern "C" void* beam_create(int batch, uint32_t seed) {
    return guarded<void*>(nullptr, [&]() -> void* {
        if (batch < 1) throw std::invalid_argument("invalid beam batch size");
        return new FullModel(parse_mode("full-adaptive-stream-lattice"), batch, seed,
                             beam_default_ticks, stream_backprop_clips);
    });
}

extern "C" void* beam_create_window(uint32_t batch, uint32_t seed, uint32_t window_ticks) {
    return guarded<void*>(nullptr, [&]() -> void* {
        if (batch < 1 || batch > unsigned(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid beam batch size");
        if (window_ticks != 10 && window_ticks != 100 && window_ticks != 1000)
            throw std::invalid_argument("expected 10, 100 or 1000 beam ticks per state");
        return new FullModel(parse_mode("full-adaptive-stream-lattice"), int(batch), seed, int(window_ticks), 1);
    });
}

extern "C" void* beam_create_sequence(uint32_t seed, uint32_t window_ticks, uint32_t max_children) {
    return beam_create_eval_sequence(seed, window_ticks, max_children, uint32_t(BeamWeights::Native));
}

extern "C" void* beam_create_eval_sequence(uint32_t seed, uint32_t window_ticks, uint32_t max_children,
                                           uint32_t weight_mode) {
    return guarded<void*>(nullptr, [&]() -> void* {
        if (weight_mode > uint32_t(BeamWeights::FloatMaster))
            throw std::invalid_argument("unknown precision for beam evaluation");
        if (window_ticks != 10 && window_ticks != 100 && window_ticks != 1000)
            throw std::invalid_argument("expected 10, 100 or 1000 beam ticks per child");
        if (!max_children || max_children > beam_sequence_max_children ||
            max_children > beam_sequence_max_ticks / window_ticks ||
            !full_shd::transport_ticks_valid(max_children * window_ticks))
            throw std::invalid_argument("beam sequence exceeds CUDA tape or launch indexing limits");
        return new FullModel(parse_mode("full-adaptive-stream-lattice"), int(max_children), seed,
                             int(window_ticks), int(max_children), BeamWeights(weight_mode));
    });
}

extern "C" size_t beam_recurrent_parameter_count() { return shape::parameters; }

extern "C" int beam_warm_start(void* handle, const float* checkpoint, size_t count) {
    return guarded(1, [&] { model(handle).warm_start_beam(checkpoint, count); return 0; });
}

extern "C" int beam_train(void* handle, const uint8_t* states, const uint8_t* distances, uint32_t count, float lr,
                           BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing beam training metrics");
        *output = model(handle).train_beam(states, distances, count, lr);
        return 0;
    });
}

extern "C" int beam_train_sequence(void* handle, const uint8_t* states, const uint8_t* distances,
                                   uint32_t count, float lr, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing beam sequence training metrics");
        *output = model(handle).train_beam(states, distances, count, lr, true);
        return 0;
    });
}

extern "C" int beam_train_sequence_adjoint(void* handle, const uint8_t* states, uint32_t count, float lr,
                                           const uint32_t* chunk_end_offsets, uint32_t chunk_count,
                                           BeamSequenceAdjoint callback, void* context, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing beam adjoint training metrics");
        *output = model(handle).train_beam_adjoint(states, count, lr, chunk_end_offsets, chunk_count,
                                                   callback, context, true, false);
        return 0;
    });
}

extern "C" int beam_train_stream_adjoint(void* handle, const uint8_t* states, uint32_t count, int reset,
                                         float lr, const uint32_t* chunk_end_offsets, uint32_t chunk_count,
                                         BeamSequenceAdjoint callback, void* context, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing beam adjoint training metrics");
        *output = model(handle).train_beam_adjoint(states, count, lr, chunk_end_offsets, chunk_count,
                                                   callback, context, reset != 0, true);
        return 0;
    });
}

extern "C" uint64_t beam_stream_ticks(void* handle) {
    return guarded(std::numeric_limits<uint64_t>::max(), [&] { return model(handle).beam_stream_ticks(); });
}

extern "C" int beam_score(void* handle, const uint8_t* states, uint32_t count, int reset, float* scores) {
    return guarded(1, [&] { model(handle).score_beam(states, count, reset != 0, scores); return 0; });
}

extern "C" int beam_init_stream_child_heads(void* handle) {
    return guarded(1, [&] { model(handle).init_stream_child_heads(); return 0; });
}

extern "C" int beam_parent_stream(void* handle, const uint8_t* states, uint32_t count,
                                  const float* distances, float lr, int reset, float* scores,
                                  BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("expected parent-stream metrics output");
        *output = model(handle).parent_stream(states, count, distances, lr, reset != 0, scores);
        return 0;
    });
}

extern "C" int beam_init_joint_parent_stream(void* handle, const float* decoder, size_t count) {
    return guarded(1, [&] { model(handle).init_joint_parent_stream(decoder, count); return 0; });
}

extern "C" int beam_parent_stream_joint(void* handle, const uint8_t* states, uint32_t count,
                                        const float* distances, const uint8_t* boards, float lr, int reset,
                                        float* scores, uint8_t* decoded, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("expected joint parent-stream metrics output");
        *output = model(handle).parent_stream_joint(states, count, distances, boards, lr, reset != 0, scores, decoded);
        return 0;
    });
}

extern "C" int beam_parent_stream_joint_direct(void* handle, const uint8_t* states, uint32_t count,
                                               const float* distances, const uint8_t* boards,
                                               const float* bellman_upper, float lr, int reset,
                                               float* scores, uint8_t* decoded, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("expected direct joint parent-stream metrics output");
        *output = model(handle).parent_stream_joint(states, count, distances, boards, lr, reset != 0,
                                                    scores, decoded, true, bellman_upper);
        return 0;
    });
}

extern "C" int beam_parent_stream_joint_ranked(void* handle, const uint8_t* states, uint32_t count,
                                               const float* distances, const uint8_t* boards,
                                               const float* bellman_upper, const float* ranking_targets,
                                               float lr, int reset, float* scores, uint8_t* decoded,
                                               BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("expected ranked joint parent-stream metrics output");
        *output = model(handle).parent_stream_joint(states, count, distances, boards, lr, reset != 0,
                                                    scores, decoded, true, bellman_upper, true, ranking_targets);
        return 0;
    });
}

extern "C" int beam_parent_stream_joint_ranked_progress(void* handle, const uint8_t* states, uint32_t count,
                                                        const float* distances, const uint8_t* boards,
                                                        const float* bellman_upper, const float* ranking_targets,
                                                        float lr, int reset, float* scores, uint8_t* decoded,
                                                        BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("expected ranked progress parent-stream metrics output");
        *output = model(handle).parent_stream_joint(states, count, distances, boards, lr, reset != 0,
                                                    scores, decoded, true, bellman_upper, true, ranking_targets, true);
        return 0;
    });
}

extern "C" size_t beam_joint_board_weights(void* handle, float* output, size_t capacity) {
    return guarded<size_t>(0, [&] { return model(handle).read_joint_board_head(output, capacity); });
}

extern "C" int beam_joint_board_restore(void* handle, const float* weights, size_t count) {
    return guarded(1, [&] { model(handle).restore_joint_board_head(weights, count); return 0; });
}

extern "C" int beam_parent_pulse(void* handle, const uint8_t* states, uint32_t count,
                                  const uint8_t* distances, float lr, float* scores, BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing parent-pulse metrics");
        *output = model(handle).parent_pulse(states, count, distances, lr, scores);
        return 0;
    });
}

extern "C" int beam_parent_pulse_receipt(void* handle, BeamParentPulseReceipt* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing parent-pulse receipt");
        *output = model(handle).parent_pulse_receipt();
        return 0;
    });
}

extern "C" int beam_parent_pulse_float_targets(void* handle, const uint8_t* states, uint32_t count,
                                              const float* distances, float lr, float* scores,
                                              BeamMetrics* output) {
    return beam_parent_pulse_float_targets_scaled(handle, states, count, distances, lr, 1.f, scores, output);
}

extern "C" int beam_parent_pulse_prefix_scores(void* handle, const uint8_t* states,
                                                uint32_t count, float* output) {
    return guarded(1, [&] {
        model(handle).parent_prefix_scores(states, count, output);
        return 0;
    });
}

extern "C" int beam_parent_pulse_features(void* handle, const uint8_t* states,
                                          uint32_t count, float* pooled) {
    return guarded(1, [&] {
        model(handle).parent_pulse_features(states, count, pooled);
        return 0;
    });
}

extern "C" int beam_parent_pulse_signed_features(void* handle, const uint8_t* states,
                                                 uint32_t count, float* pooled) {
    return guarded(1, [&] {
        model(handle).parent_signed_readout(states, count, nullptr, nullptr, pooled);
        return 0;
    });
}

extern "C" int beam_parent_pulse_signed_scores(void* handle, const uint8_t* states,
                                               uint32_t count, const float* head, float* scores) {
    return guarded(1, [&] {
        model(handle).parent_signed_readout(states, count, head, scores, nullptr);
        return 0;
    });
}

#ifdef SHD_CUBE_TRAIN
extern "C" int beam_cube_train_bind(void* handle,const float* in,const float* head) {
    return guarded(1,[&]{model(handle).cube_train_bind(in,head);return 0;});
}
extern "C" int beam_cube_train_export(void* handle,float* in,float* head) {
    return guarded(1,[&]{model(handle).cube_train_export(in,head);return 0;});
}
extern "C" int beam_cube_train32(void* handle,const uint8_t* boards,const float* y,float* h,float lr,float io_lr) {
    return guarded(1,[&]{model(handle).cube_train32(boards,y,h,lr,io_lr);return 0;});
}
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
extern "C" int beam_cube_next_labels(void* handle,const uint8_t* colors) {
    return guarded(1,[&]{model(handle).cube_next_labels(colors);return 0;});
}
extern "C" int beam_cube_segments32(void* handle,const uint8_t* boards,const float* y,float* h,
                                     float lr,float io_lr,uint32_t starts) {
    return guarded(1,[&]{model(handle).cube_train32(boards,y,h,lr,io_lr,starts);return 0;});
}
#endif
#endif
extern "C" int beam_cube_bind(void* handle, const float* input, const float* readout) {
    return guarded(1, [&] { model(handle).cube_bind(input,readout); return 0; });
}
extern "C" int beam_cube_score(void* handle, const uint8_t* state, float* out) {
    return guarded(1, [&] { model(handle).cube_score(state,out); return 0; });
}
#ifdef SHD_CUBE_COUNTS
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
extern "C" void beam_cube_path_work(void* handle,uint64_t* work) {
    model(handle).path_work(work);
}
extern "C" int beam_cube_path_many(void* handle,const uint8_t* boards,const uint8_t* parents,
                                    float* out,int n,int reset) {
    return guarded(1,[&] {model(handle).cube_path_many(boards,parents,out,n,reset!=0);return 0;});
}
#endif
extern "C" int beam_cube_many(void* handle, const uint8_t* boards, float* out, int n) {
    return guarded(1,[&] {model(handle).cube_many(boards,out,n);return 0;});
}
#endif
extern "C" int beam_hybrid_begin(void* handle, const float* drive) {
    return guarded(1, [&] { model(handle).hybrid_begin(drive, true); return 0; });
}

extern "C" int beam_hybrid_begin_inference(void* handle, const float* drive) {
    return guarded(1, [&] { model(handle).hybrid_begin(drive, false); return 0; });
}

extern "C" int beam_hybrid_advance(void* handle, uint32_t until_tick, float* pooled) {
    return guarded(1, [&] { model(handle).hybrid_advance(until_tick, pooled); return 0; });
}

extern "C" int beam_hybrid_backward(void* handle, const float* pooled_adjoint, float lr, float* drive_adjoint) {
    return guarded(1, [&] { model(handle).hybrid_backward(pooled_adjoint, lr, drive_adjoint); return 0; });
}

extern "C" int beam_hybrid_backward_batch(void* handle, const float* pooled_adjoint, float lr,
                                          float* drive_adjoint, uint32_t index, uint32_t count) {
    return guarded(1, [&] { model(handle).hybrid_backward(pooled_adjoint, lr, drive_adjoint, index, count); return 0; });
}

extern "C" int beam_parent_branch_scores(void* handle, const uint8_t* pairs, uint32_t count,
                                          int carry, float* scores) {
    return guarded(1, [&] {
        model(handle).parent_branch_scores(pairs, count, carry != 0, scores);
        return 0;
    });
}

extern "C" uint32_t beam_frontier_window_shape() {
    return (uint32_t(frontier_slots) << 16) | uint32_t(frontier_window_ticks);
}

extern "C" int beam_frontier_window(void* handle, const uint8_t* states, uint32_t count,
                                      const float* head, float* scores, float* features) {
    return guarded(1, [&] {
        model(handle).score_frontier_window(states, count, head, scores, features);
        return 0;
    });
}

extern "C" int beam_frontier_window_slots(void* handle, const uint8_t* states, uint32_t count,
                                            const float* head, float* scores, float* features) {
    return guarded(1, [&] {
        model(handle).score_frontier_window(states, count, head, scores, features, true);
        return 0;
    });
}

extern "C" int beam_frontier_window_train(void* handle, const uint8_t* states, uint32_t count,
                                            const float* head, const float* targets, float lr,
                                            float* scores, float* features) {
    return guarded(1, [&] {
        model(handle).train_frontier_window(states, count, head, targets, lr, scores, features);
        return 0;
    });
}

extern "C" int beam_parent_pulse_float_targets_scaled(void* handle, const uint8_t* states,
                                                     uint32_t count, const float* distances, float base_lr,
                                                     float readout_weight_scale, float* scores,
                                                     BeamMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing parent-pulse metrics");
        *output = model(handle).parent_pulse(states, count, distances, base_lr, scores, readout_weight_scale);
        return 0;
    });
}

extern "C" int beam_enable_parent_projection(void* handle) {
    return guarded(1, [&] { model(handle).enable_parent_projection(); return 0; });
}

extern "C" int beam_enable_parent_fast_inference(void* handle) {
    return guarded(1, [&] { model(handle).enable_parent_fast_inference(); return 0; });
}

extern "C" size_t beam_parent_projection_weights(void* handle, float* output, size_t capacity) {
    return guarded<size_t>(0, [&] { return model(handle).read_parent_projection(output, capacity); });
}

extern "C" int beam_parent_projection_restore(void* handle, const float* weights, size_t count) {
    return guarded(1, [&] { model(handle).restore_parent_projection(weights, count); return 0; });
}

extern "C" int beam_enable_parent_residual(void* handle) {
    return guarded(1, [&] { model(handle).enable_parent_residual(); return 0; });
}

extern "C" size_t beam_parent_residual_weights(void* handle, float* output, size_t capacity) {
    return guarded<size_t>(0, [&] { return model(handle).read_parent_residual(output, capacity); });
}

extern "C" int beam_parent_residual_restore(void* handle, const float* weights, size_t count) {
    return guarded(1, [&] { model(handle).restore_parent_residual(weights, count); return 0; });
}

extern "C" int beam_parent_reconstruct(void* handle, const uint8_t* states, uint32_t count,
                                       const float* distances, float lr, float readout_weight_scale,
                                       float auxiliary_weight, BeamBoardMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing board reconstruction metrics");
        *output = model(handle).reconstruct_parents(states, count, distances, lr, readout_weight_scale, auxiliary_weight);
        return 0;
    });
}

extern "C" size_t beam_board_head_weights(void* handle, float* output, size_t capacity) {
    return guarded<size_t>(0, [&] { return model(handle).read_board_head(output, capacity); });
}

extern "C" int beam_board_head_restore(void* handle, const float* weights, size_t count) {
    return guarded(1, [&] { model(handle).restore_board_head(weights, count); return 0; });
}

extern "C" size_t beam_feature_width() { return readout_width; }

extern "C" int beam_get_features(void* handle, const uint8_t* states, uint32_t count, int reset, float* features) {
    return guarded(1, [&] { model(handle).get_beam_features(states, count, reset != 0, features); return 0; });
}

extern "C" int beam_spike_probe_begin(void* handle) {
    return guarded(1, [&] { model(handle).begin_spike_probe(); return 0; });
}

extern "C" int beam_spike_probe_layer(void* handle, const uint8_t* states, uint32_t count, int reset,
                                       const float* centered_targets, const uint8_t* keep_triple,
                                       float* pooled_out, float* raw_scores) {
    return guarded(1, [&] {
        model(handle).spike_probe_layer(states, count, reset != 0, centered_targets, keep_triple,
                                       pooled_out, raw_scores);
        return 0;
    });
}

extern "C" int beam_spike_probe_finish(void* handle, const float* regularizers, uint32_t count,
                                        uint32_t triple_count) {
    return guarded(1, [&] { model(handle).finish_spike_probe(regularizers, count, triple_count); return 0; });
}
