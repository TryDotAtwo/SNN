#include "fits_dynamics.cuh"
#include "shd_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "event_census.cuh"

#ifndef EVENT_CELL_KIND
#define EVENT_CELL_KIND 0
#endif
#ifndef EVENT_INPUT_GAIN
#define EVENT_INPUT_GAIN 1
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

#ifndef FITS_FIRST_WIDTH
#define FITS_FIRST_WIDTH 128
#endif
#ifndef FITS_TILE_WIDTH
#define FITS_TILE_WIDTH 65536
#endif

#ifndef FITS_NEURONS
#define FITS_NEURONS 1059840
#endif
#ifndef SNN_OUTPUT_CLASSES
#define SNN_OUTPUT_CLASSES 20
#endif
constexpr int neuron_count = FITS_NEURONS;
constexpr int first_width = FITS_FIRST_WIDTH;
constexpr int second_width = neuron_count - first_width;
constexpr int tile_width = FITS_TILE_WIDTH;
constexpr int ticks = 100;
constexpr int inputs = 140;
constexpr int classes = SNN_OUTPUT_CLASSES;
static_assert(EVENT_CELL_KIND >= 0 && EVENT_CELL_KIND <= 2);
constexpr int cell_params = EVENT_CELL_KIND == 0 ? fits::coordinates : 0;
constexpr float lif_leak = 0.85f;
constexpr float adaptation_decay = 0.9f;
constexpr float adaptation = EVENT_CELL_KIND == 2 ? 0.05f : 0.0f;
#ifndef RECALL_MODE
#define RECALL_MODE 0
#endif
// 0 preserves the original count head. 1 and 2 see only the terminal trace.
static_assert(RECALL_MODE >= 0 && RECALL_MODE <= 6);
static_assert(RECALL_MODE == 0 || EVENT_CELL_KIND == 1);
#if EVENT_CELL_KIND == 0
using CellTape = fits::Tape;
#elif RECALL_MODE == 2 || RECALL_MODE == 3 || RECALL_MODE >= 5
struct CellTape { float delta, gate, innovation; };
#else
struct CellTape { float delta; };
#endif
constexpr int threads = 256;
constexpr float gradient_scale = 128.0f;
constexpr float keep_probability = 0.7f;
constexpr std::uint32_t keep_boundary = 3006477107u;
constexpr float default_readout_lr_scale = 0.01f;
constexpr bool shallow = first_width == 0;
static_assert(first_width >= 0 && first_width < tile_width && second_width >= tile_width);
static_assert(!shallow || EVENT_CELL_KIND == 1, "one-layer control uses LIF");
constexpr int last_inputs = shallow ? inputs : first_width;

enum class Mode { full, readout, random };

struct Layer {
    int input;
    int width;
    std::size_t weight;
    std::size_t bias;
    std::size_t dynamics;
};

constexpr std::size_t first_weights = std::size_t(first_width) * inputs;
constexpr std::size_t second_weights = std::size_t(second_width) * last_inputs;
constexpr std::size_t half_entries = first_weights + second_weights;
constexpr Layer first{inputs, first_width, 0, half_entries, half_entries + first_width};
constexpr Layer second{last_inputs, second_width, first_weights,
    first.dynamics + std::size_t(first_width) * cell_params,
    first.dynamics + std::size_t(first_width) * cell_params + second_width};
constexpr std::size_t output_weight = second.dynamics + std::size_t(second_width) * cell_params;
constexpr std::size_t output_bias = output_weight + std::size_t(second_width) * classes;
constexpr std::size_t parameter_count = output_bias + classes;

thread_local std::string last_error;

void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void checked(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(int(status)));
    }
}

int grid(std::size_t count) { return static_cast<int>((count + threads - 1) / threads); }

float readout_lr_scale() {
    const char* text = std::getenv("FITS_READOUT_LR_SCALE");
    if (!text) return default_readout_lr_scale;
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) || value <= 0) {
        throw std::invalid_argument("FITS_READOUT_LR_SCALE must be a positive finite number");
    }
    return value;
}

std::uint32_t progress_interval() {
    const char* text = std::getenv("FITS_PROGRESS_INTERVAL");
    if (!text) return 0;
    std::uint32_t value{};
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || (value != 0 && value < 256)) {
        throw std::invalid_argument("FITS_PROGRESS_INTERVAL must be 0 or at least 256 clips");
    }
    return value;
}

template<class T> struct Device {
    T* pointer{};
    Device() = default;
    explicit Device(std::size_t count) { allocate(count); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (pointer) cudaFree(pointer); }

    void allocate(std::size_t count) {
        if (pointer) checked(cudaFree(std::exchange(pointer, nullptr)), "free GPU buffer");
        checked(cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(T)), "allocate GPU buffer");
    }
};

struct Blas {
    cublasHandle_t handle{};
    Blas() { checked(cublasCreate(&handle), "create BLAS handle"); }
    ~Blas() { cublasDestroy(handle); }
};

struct Data {
    Device<std::uint8_t> frames;
    Device<std::uint8_t> labels;
    std::uint32_t samples{};
};

struct Totals {
    double loss;
    unsigned correct, bad, updated;
};

__device__ std::uint32_t hash(std::uint32_t key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    return key ^ (key >> 16);
}

__global__ void randomize(float* dst, std::size_t count, float bound, std::uint32_t seed) {
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float unit = float(hash(seed ^ static_cast<std::uint32_t>(index)) >> 8) * (1.0f / 16777216.0f);
    dst[index] = (2.0f * unit - 1.0f) * bound;
}

__global__ void initialize_cells(float* dynamic, int width) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= width) return;
    float* raw = dynamic + std::size_t(cell) * fits::coordinates;
    raw[0] = logf(16.0f) * (float(cell) / (width > 1 ? width - 1 : 1));
    raw[1] = raw[2] = 0;
    raw[3] = raw[4] = -3.0f;
}

__global__ void pack_weights(const float* master, __half* half, std::size_t count) {
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) half[index] = __float2half_rn(master[index]);
}

__global__ void encode(const std::uint8_t* src, __half* dst) {
#if RECALL_MODE == 6
    int tick=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(tick>=ticks)return;
    int lane=threadIdx.x%32;
    bool event=false;
    for(int j=lane;j<inputs;j+=32){
        int i=tick*inputs+j;
        event|=src[i]>=3;
        dst[i]=__float2half_rn(float(src[i])*float(EVENT_INPUT_GAIN));
    }
    bool send=__any_sync(0xffffffffu,event);
    if(!lane)dst[ticks*inputs+tick]=__float2half_rn(float(send));
#else
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < ticks * inputs) dst[index] = __float2half_rn(float(src[index]) * float(EVENT_INPUT_GAIN));
#endif
}

template<bool Training>
__device__ float spike_scale(std::uint32_t key, int neuron, int tick) {
    if constexpr (!Training) return 1.0f;
    const auto tagged = key ^ (std::uint32_t(neuron) * 0x9e3779b9u) ^ (std::uint32_t(tick) * 0x85ebca6bu);
    return hash(tagged) < keep_boundary ? 1.0f / keep_probability : 0.0f;
}

__device__ fits::Coefficients read_coefficients(const float* row) {
    return fits::coefficients(row[0], row[1], row[2], row[3], row[4]);
}

template<bool Training, bool Save, bool Readout>
__global__ void temporal(const __half* projected, const float* bias, const float* dynamic,
                         int width, int first_neuron, std::uint32_t key,
                         __half* output, float* pooled, CellTape* tape, const __half* frames) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= width) return;
#if EVENT_CELL_KIND == 0
    const auto c = read_coefficients(dynamic + std::size_t(cell) * cell_params);
#endif
    const float input_bias = bias[cell];
    fits::State state{};
    float total = 0;
    for (int tick = 0; tick < ticks; ++tick) {
        const auto i = std::size_t(tick) * width + cell;
        CellTape state_tape{};
#if EVENT_CELL_KIND == 0
        const float spike = fits::advance(c, __half2float(projected[i]) + input_bias, state, state_tape);
#else
        const float u = __half2float(projected[i]) + input_bias;
        float v = lif_leak * state.v + u;
#if RECALL_MODE == 3 || RECALL_MODE >= 5
        if constexpr (!Readout) {
            // Hold the membrane in silence. Both write polarity and gate depend on learned input.
            const float g = fminf(1.f, fmaxf(0.f, fabsf(u) - .25f));
            state_tape.gate = g;
            const float target = RECALL_MODE==3 ? u : copysignf(3.f,u);
            // sign is constant wherever the gate is open, including its linear segment.
            state_tape.innovation = (RECALL_MODE==3 ? g : 0.f) +
                ((g > 0.f && g < 1.f) ? (target-state.v)*copysignf(1.f,u) : 0.f);
            v = fmaf(g,target-state.v,state.v);
        }
#endif
        state_tape.delta = v - (1.f + adaptation * state.a);
#if RECALL_MODE == 6
        // A closed output also blocks the spike surrogate but keeps the membrane adjoint.
        if constexpr (!Readout) if(__half2float(frames[ticks*inputs+tick])==0.f)state_tape.delta=-2.f;
#endif
        const float spike = float(state_tape.delta > 0.f);
        state.v = v - spike;
#if RECALL_MODE == 3 || RECALL_MODE >= 5
        if constexpr (!Readout) state.v = v;
#endif
        state.a = adaptation_decay * state.a + spike;
#endif
        const float transmitted = spike == 0 ? 0.0f : spike_scale<Training>(key, first_neuron + cell, tick);
        if constexpr (Readout) {
#if RECALL_MODE == 2
            // The learned synaptic drive controls both polarity and overwrite.
            const float drive = __half2float(projected[i]) + input_bias;
            const float gate = fminf(1.f, fmaxf(0.f, fabsf(drive) - .25f));
            const float innovation = transmitted - total;
            state_tape.gate = gate;
            state_tape.innovation = innovation * (gate > 0.f && gate < 1.f ?
                                                    copysignf(1.f, drive) : 0.f);
            total = fmaf(gate, innovation, total);
#elif RECALL_MODE >= 3
            total = transmitted;
#elif RECALL_MODE == 1
            total = fmaf(.97f, total, .03f * transmitted);
#else
            total += transmitted;
#endif
        }
        else output[i] = __float2half_rn(transmitted);
        if constexpr (Save) tape[i] = state_tape;
    }
    if constexpr (Readout) pooled[cell] = total;
}

__global__ void cross_entropy(const float* logits, const std::uint8_t* label, float* grad_logits, Totals* totals) {
    const int sample_label = *label;
    int prediction = 0;
    for (int c = 1; c < classes; ++c) if (logits[c] > logits[prediction]) prediction = c;
    const float max_logit = logits[prediction];
    float sum = 0;
    for (int c = 0; c < classes; ++c) {
        const float exponent = expf(logits[c] - max_logit);
        grad_logits[c] = exponent;
        sum += exponent;
    }
    const float value = logf(sum) - (logits[sample_label] - max_logit);
    if (!isfinite(value)) {
        totals->bad = 1;
        for (int c = 0; c < classes; ++c) grad_logits[c] = 0;
        return;
    }
    totals->loss += value;
    totals->correct += unsigned(prediction == sample_label);
    for (int c = 0; c < classes; ++c) {
        grad_logits[c] = (grad_logits[c] / sum - float(c == sample_label)) * gradient_scale;
    }
}

__global__ void accumulate_readout(const float* weights, const float* pooled, const float* g_logits,
                                   float* d_pooled, float* d_weight, int width) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= width) return;
    const int offset = cell * classes;
    const float spike_count = pooled[cell];
    float grad = 0;
    #pragma unroll
    for (int cls = 0; cls < classes; ++cls) {
        const float propagated = g_logits[cls];
        grad += propagated * weights[offset + cls];
        d_weight[offset + cls] += propagated * spike_count;
    }
    d_pooled[cell] = grad;
}

__global__ void accumulate_frozen_readout(const float* pooled, const float* g_logits, float* d_weight) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < second_width * classes) d_weight[i] += pooled[i / classes] * g_logits[i % classes];
}

__global__ void accumulate_output_bias(const float* source, float* destination) {
    const int c = threadIdx.x;
    destination[c] += source[c];
}

template<bool Readout>
__global__ void temporal_backward(const float* dynamic, const CellTape* tape, const float* spike_gradient,
                                  int width, int first_neuron, std::uint32_t key,
                                  __half* d_input, float* d_dynamic, float* d_bias, Totals* totals) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= width) return;
#if EVENT_CELL_KIND == 0
    const auto parameter = std::size_t(cell) * cell_params;
    const auto c = read_coefficients(dynamic + parameter);
#endif
    fits::State carry{};
    fits::ParameterGrad grad{};
    bool valid = true;
#if RECALL_MODE
    float trace_grad = Readout ? spike_gradient[cell] : 0.f;
#endif
    for (int tick = ticks - 1; tick >= 0; --tick) {
        const auto i = std::size_t(tick) * width + cell;
#if RECALL_MODE == 2
        const float gate = Readout ? tape[i].gate : 0.f;
        const float upstream = Readout ? trace_grad * gate : spike_gradient[i];
        const float direct = Readout ? trace_grad * tape[i].innovation : 0.f;
        trace_grad *= 1.f - gate;
#elif RECALL_MODE >= 3
        const float upstream = Readout ? (tick == ticks-1 ? trace_grad : 0.f) : spike_gradient[i];
#elif RECALL_MODE == 1
        const float upstream = Readout ? trace_grad * .03f : spike_gradient[i];
        trace_grad *= .97f;
#else
        const float upstream = spike_gradient[Readout ? cell : i];
#endif
        const float g_spike = upstream * spike_scale<true>(key, first_neuron + cell, tick);
#if EVENT_CELL_KIND == 0
        const float g_input = fits::backward(c, tape[i], g_spike, carry, grad);
#else
        // Same triangular surrogate as FiTS. Unit subtractive reset.
        const float d = fmaxf(0.f, 2.f * (1.f - 2.f * fabsf(tape[i].delta)));
        const bool hold = (RECALL_MODE == 3 || RECALL_MODE >= 5) && !Readout;
        const float gz = d * (g_spike - (hold ? 0.f : carry.v) + carry.a);
        const float membrane_grad = carry.v + gz;
        carry.v = lif_leak * membrane_grad;
#if RECALL_MODE == 2
        const float g_input = membrane_grad + direct;
#elif RECALL_MODE == 3 || RECALL_MODE >= 5
        if constexpr (!Readout) carry.v = (1.f-tape[i].gate)*membrane_grad;
        const float g_input = Readout ? membrane_grad : membrane_grad*tape[i].innovation;
#else
        const float g_input = membrane_grad;
#endif
        carry.a = adaptation_decay * carry.a - adaptation * gz;
        grad.bias += g_input;
#endif
        const bool representable = fabsf(g_input) <= 65504.0f;
        valid = valid && representable;
        d_input[i] = __float2half_rn(representable ? g_input : 0.0f);
    }
    if (!valid) atomicOr(&totals->bad, 1u);
#if EVENT_CELL_KIND == 0
    d_dynamic[parameter] += grad.frequency;
    d_dynamic[parameter + 1] += grad.beta1;
    d_dynamic[parameter + 2] += grad.beta2;
    d_dynamic[parameter + 3] += grad.lambda1;
    d_dynamic[parameter + 4] += grad.lambda2;
#endif
    d_bias[cell] += grad.bias;
}

__global__ void adam(float* master, __half* half, const float* gradient, float* m, float* v,
                     std::size_t first_parameter, std::size_t count, float denominator,
                     float learning_rate, float readout_lr, float m_correction, float v_correction, float frequency_limit,
                     bool measure_updates, Totals* totals) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool changed = false;
    if (i < count) {
        const auto p = first_parameter + i;
        const float g = gradient[i] / denominator;
        if (isfinite(g)) {
            const float m_new = 0.9f * m[i] + 0.1f * g;
            const float v_new = 0.999f * v[i] + 0.001f * g * g;
            m[i] = m_new;
            v[i] = v_new;
            const float step_size = p >= output_weight ? readout_lr : learning_rate;
            float value = master[p] - step_size * (m_new * m_correction) /
                (sqrtf(v_new * v_correction) + 1e-8f);
            const bool is_first_temporal = p >= first.dynamics && p < second.bias;
            const bool is_second_temporal = p >= second.dynamics && p < output_weight;
            const std::size_t temporal_base = is_first_temporal ? first.dynamics : second.dynamics;
            if ((is_first_temporal || is_second_temporal) && (p - temporal_base) % fits::coordinates == 0) {
                value = fminf(value, frequency_limit);
            }
            changed = measure_updates && (is_first_temporal || is_second_temporal) && value != master[p];
            if (!isfinite(value) || !isfinite(v_new)) atomicOr(&totals->bad, 1u);
            master[p] = value;
            if (p < half_entries) half[p] = __float2half_rn(value);
        } else {
            atomicOr(&totals->bad, 1u);
        }
    }
    if (measure_updates) {
        const unsigned updates = __ballot_sync(0xffffffffu, changed);
        if ((threadIdx.x & 31u) == 0 && updates) atomicAdd(&totals->updated, __popc(updates));
    }
}

class Model {
public:
    Model(Mode mode, int batch, std::uint32_t seed) : mode_(mode), batch_(batch), seed_(seed),
        training_base_(mode == Mode::readout ? output_weight : 0), lr_scale_(readout_lr_scale()),
        progress_(progress_interval()) {
        if constexpr (!shallow) randomize<<<grid(first_weights), threads>>>(master_.pointer, first_weights,
            1.0f / std::sqrt(float(inputs)), seed ^ 0xa2c8ce19u);
        randomize<<<grid(second_weights), threads>>>(master_.pointer + second.weight, second_weights,
            1.0f / std::sqrt(float(last_inputs)), seed ^ 0x4daa12fdu);
        if constexpr (!shallow) randomize<<<grid(first.width), threads>>>(master_.pointer + first.bias, first.width,
            1.0f / std::sqrt(float(inputs)), seed ^ 0xb705cd87u);
        randomize<<<grid(second.width), threads>>>(master_.pointer + second.bias, second.width,
            1.0f / std::sqrt(float(last_inputs)), seed ^ 0x06ad7e1du);
        randomize<<<grid(parameter_count - output_weight), threads>>>(master_.pointer + output_weight,
            parameter_count - output_weight, 1.0f / std::sqrt(float(second_width)), seed ^ 0x1af9d136u);
#if EVENT_CELL_KIND == 0
        initialize_cells<<<grid(first.width), threads>>>(master_.pointer + first.dynamics, first.width);
        initialize_cells<<<grid(second.width), threads>>>(master_.pointer + second.dynamics, second.width);
#endif
        recast();
        checked(cudaDeviceSynchronize(), "initialize FiTS weights");
    }

    void upload(const std::uint8_t* frames, const std::uint8_t* labels, std::uint32_t count, int split) {
        if (split < 0 || split > 1 || !count || !frames || !labels) throw std::invalid_argument("invalid SHD split");
        const auto end = labels + count;
        if (std::any_of(labels, end, [](std::uint8_t label) { return label >= classes; })) {
            throw std::invalid_argument("SHD label outside class range");
        }
        auto& dst = datasets_[split];
        dst.samples = 0;
        const auto elements = std::size_t(count) * ticks * inputs;
        dst.frames.allocate(elements);
        dst.labels.allocate(count);
        checked(cudaMemcpy(dst.frames.pointer, frames, elements, cudaMemcpyHostToDevice), "upload SHD frames");
        checked(cudaMemcpy(dst.labels.pointer, labels, count, cudaMemcpyHostToDevice), "upload SHD labels");
        dst.samples = count;
    }

    ShdMetrics epoch(int split, const std::uint32_t* indices, std::uint32_t count, bool training, float lr) {
        if (split < 0 || split > 1 || !count || !indices || !datasets_[split].samples) {
            throw std::invalid_argument("invalid SHD epoch indices");
        }
        if (training && (mode_ == Mode::random || !std::isfinite(lr) || lr <= 0)) {
            throw std::invalid_argument("invalid FiTS training mode or learning rate");
        }
        const float readout_lr = lr * lr_scale_;
        if (training && (!std::isfinite(readout_lr) || readout_lr <= 0)) {
            throw std::invalid_argument("FiTS effective readout learning rate is invalid");
        }
        const auto& data = datasets_[split];
        for (std::uint32_t i = 0; i < count; ++i) {
            if (indices[i] >= data.samples) throw std::invalid_argument("SHD sample index out of bounds");
        }
        if (training) ensure_training();
        const char* census = !training ? std::getenv("SNN_SPIKE_CENSUS") : nullptr;
        Device<unsigned long long> spike_total;
        if (census) {
            if (tile_width != second_width) throw std::invalid_argument("census requires one second-layer tile");
            spike_total.allocate(2);
            checked(cudaMemsetAsync(spike_total.pointer, 0, 2*sizeof(unsigned long long)), "reset spike totals");
        }
        const auto start = std::chrono::steady_clock::now();
        checked(cudaMemsetAsync(totals_.pointer, 0, sizeof(Totals)), "clear FiTS epoch totals");
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto idx = indices[i];
            const auto input = data.frames.pointer + std::size_t(idx) * ticks * inputs;
            if (training) {
                if (i % std::uint32_t(batch_) == 0) {
                    checked(cudaMemsetAsync(grad_.pointer, 0, trained_parameters() * sizeof(float)), "clear batch gradients");
                }
                if (mode_ == Mode::full) {
                    const std::uint32_t key = seed_ ^ (++training_sample_ * 0x9e3779b9u);
                    sample<true, true>(input, data.labels.pointer + idx, key);
                } else {
                    sample<true, false>(input, data.labels.pointer + idx, 0);
                }
                const auto in_batch = int(i % std::uint32_t(batch_)) + 1;
                if (in_batch == batch_ || i + 1 == count) step(in_batch, lr, readout_lr, i + 1 == count);
                const auto complete = i + 1;
                if (progress_ && complete < count && complete % progress_ == 0) {
                    Totals partial{};
                    checked(cudaMemcpy(&partial, totals_.pointer, sizeof(partial), cudaMemcpyDeviceToHost),
                        "read FiTS progress");
                    if (partial.bad) throw std::runtime_error("FiTS non-finite value or FP16 gradient overflow");
                    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    std::fprintf(stderr, "FiTS train %u/%u clips loss %.5f acc %.4f, %.2f clips/s\n", complete,
                        count, partial.loss / complete, double(partial.correct) / complete, complete / elapsed);
                    std::fflush(stderr);
                }
            } else {
                sample<false, false>(input, data.labels.pointer + idx, 0);
                if (census) {
                    if constexpr (!shallow)
                        event_panel::tally<<<16,256>>>(first_spikes_.pointer, ticks * first_width, spike_total.pointer);
                    event_panel::tally<<<8,256>>>(pooled_.pointer, second_width, spike_total.pointer + int(!shallow));
                }
            }
        }
        checked(cudaGetLastError(), "submit FiTS kernels");
        if (census) event_panel::report(census, count, spike_total.pointer, !shallow);
        Totals totals{};
        checked(cudaMemcpy(&totals, totals_.pointer, sizeof(totals), cudaMemcpyDeviceToHost), "download FiTS metrics");
        if (totals.bad) throw std::runtime_error("FiTS produced a non-finite value or an FP16 gradient overflow");
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return {totals.loss / count, double(totals.correct) / count, seconds, count, totals.updated};
    }

    std::size_t weights(float* output, std::size_t count) const {
        if (!output) return parameter_count;
        if (count < parameter_count) throw std::invalid_argument("FiTS weight destination too short");
        checked(cudaMemcpy(output, master_.pointer, parameter_count * sizeof(float), cudaMemcpyDeviceToHost),
            "download FiTS weights");
        return parameter_count;
    }

    void restore(const float* input, std::size_t count) {
        if (!input || count != parameter_count) throw std::invalid_argument("FiTS checkpoint weight count mismatch");
        if (std::any_of(input, input + count, [](float value) { return !std::isfinite(value); })) {
            throw std::invalid_argument("FiTS checkpoint contains a non-finite weight");
        }
        checked(cudaMemcpy(master_.pointer, input, count * sizeof(float), cudaMemcpyHostToDevice), "restore FiTS weights");
        recast();
    }

private:
    std::size_t trained_parameters() const { return parameter_count - training_base_; }
    float* gradient(std::size_t p) { return grad_.pointer + (p - training_base_); }

    void recast() {
        pack_weights<<<grid(half_entries), threads>>>(master_.pointer, weights_.pointer, half_entries);
        checked(cudaGetLastError(), "pack FiTS weights to FP16");
    }

    void ensure_training() {
        if (grad_.pointer) return;
        grad_.allocate(trained_parameters());
        moment_.allocate(trained_parameters());
        variance_.allocate(trained_parameters());
        checked(cudaMemsetAsync(moment_.pointer, 0, trained_parameters() * sizeof(float)), "clear Adam moment");
        checked(cudaMemsetAsync(variance_.pointer, 0, trained_parameters() * sizeof(float)), "clear Adam variance");
        if (mode_ == Mode::full) {
            if constexpr (!shallow) first_tape_.allocate(std::size_t(ticks) * first_width);
            second_tape_.allocate(std::size_t(ticks) * tile_width);
            if constexpr (!shallow) dx1_.allocate(std::size_t(ticks) * first_width);
            current_gradient_.allocate(std::size_t(ticks) * tile_width);
        } else {
            frozen_features_.allocate(second_width);
        }
    }

    void project(const Layer& layer, int offset, int width, const __half* input) {
        constexpr float one = 1, zero = 0;
        const auto* weight = weights_.pointer + layer.weight + std::size_t(offset) * layer.input;
        checked(cublasGemmEx(blas_.handle, CUBLAS_OP_T, CUBLAS_OP_N, width, ticks, layer.input,
            &one, weight, CUDA_R_16F, layer.input, input, CUDA_R_16F, layer.input,
            &zero, projected_.pointer, CUDA_R_16F, width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "FiTS projection");
    }

    void project_backward(const Layer& layer, int offset, int width, const __half* input, float* d_previous) {
        constexpr float one = 1;
        const auto start = layer.weight + std::size_t(offset) * layer.input;
        if (d_previous) {
            checked(cublasGemmEx(blas_.handle, CUBLAS_OP_N, CUBLAS_OP_N, layer.input, ticks, width,
                &one, weights_.pointer + start, CUDA_R_16F, layer.input, current_gradient_.pointer, CUDA_R_16F, width,
                &one, d_previous, CUDA_R_32F, layer.input, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "FiTS projection input gradient");
        }
        checked(cublasGemmEx(blas_.handle, CUBLAS_OP_N, CUBLAS_OP_T, layer.input, width, ticks,
            &one, input, CUDA_R_16F, layer.input, current_gradient_.pointer, CUDA_R_16F, width,
            &one, gradient(start), CUDA_R_32F, layer.input, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "FiTS projection weight gradient");
    }

    template<bool Training, bool Save, bool Readout>
    void state_forward(const Layer& layer, int offset, int width, std::uint32_t key, CellTape* tape,
                       float* pooled) {
        const auto* bias = master_.pointer + layer.bias + offset;
        const auto* dynamic = master_.pointer + layer.dynamics + std::size_t(offset) * cell_params;
        const int base = Readout ? first_width + offset : offset;
        temporal<Training, Save, Readout><<<grid(width), threads>>>(projected_.pointer, bias, dynamic,
            width, base, key, first_spikes_.pointer, pooled, tape, frames_.pointer);
    }

    template<bool Readout>
    void state_backward(const Layer& layer, int offset, int width, const CellTape* tape,
                        const float* upstream, std::uint32_t key) {
        const auto p = layer.dynamics + std::size_t(offset) * cell_params;
        const int base = Readout ? first_width + offset : offset;
        temporal_backward<Readout><<<grid(width), threads>>>(master_.pointer + p, tape, upstream,
            width, base, key, current_gradient_.pointer, gradient(p), gradient(layer.bias + offset), totals_.pointer);
    }

    template<bool Training, bool LearnHidden>
    void sample(const std::uint8_t* input, const std::uint8_t* label, std::uint32_t key) {
        encode<<<grid(ticks * (RECALL_MODE==6 ? 32 : inputs)), threads>>>(input, frames_.pointer);
        if constexpr (!shallow) {
            project(first, 0, first_width, frames_.pointer);
            state_forward<LearnHidden, LearnHidden, false>(first, 0, first_width, key, first_tape_.pointer, nullptr);
        }
        checked(cudaMemcpyAsync(logits_.pointer, master_.pointer + output_bias,
            classes * sizeof(float), cudaMemcpyDeviceToDevice), "set FiTS readout bias");
        constexpr float one = 1;
        for (int offset = 0; offset < second_width; offset += tile_width) {
            const int width = std::min(tile_width, second_width - offset);
            project(second, offset, width, shallow ? frames_.pointer : first_spikes_.pointer);
            float* pooled = pooled_.pointer;
            if constexpr (Training && !LearnHidden) pooled = frozen_features_.pointer + offset;
            state_forward<LearnHidden, false, true>(second, offset, width, key, nullptr, pooled);
            checked(cublasSgemv(blas_.handle, CUBLAS_OP_N, classes, width, &one,
                master_.pointer + output_weight + std::size_t(offset) * classes, classes,
                pooled, 1, &one, logits_.pointer, 1), "FiTS pooled readout");
        }
        cross_entropy<<<1, 1>>>(logits_.pointer, label, logits_gradient_.pointer, totals_.pointer);
        if constexpr (Training) {
            accumulate_output_bias<<<1, classes>>>(logits_gradient_.pointer, gradient(output_bias));
            if constexpr (LearnHidden) {
                backpropagate_hidden(key);
            } else {
                accumulate_frozen_readout<<<grid(std::size_t(second_width) * classes), threads>>>(
                    frozen_features_.pointer, logits_gradient_.pointer, gradient(output_weight));
            }
        }
    }

    void backpropagate_hidden(std::uint32_t key) {
        if constexpr (!shallow) checked(cudaMemsetAsync(dx1_.pointer, 0, ticks * first_width * sizeof(float)),
            "clear FiTS first-layer feedback");
        for (int offset = 0; offset < second_width; offset += tile_width) {
            const int width = std::min(tile_width, second_width - offset);
            const auto* activities = shallow ? frames_.pointer : first_spikes_.pointer;
            project(second, offset, width, activities);
            state_forward<true, true, true>(second, offset, width, key, second_tape_.pointer, pooled_.pointer);
            const auto p = output_weight + std::size_t(offset) * classes;
            accumulate_readout<<<grid(width), threads>>>(master_.pointer + p, pooled_.pointer,
                logits_gradient_.pointer, pool_gradient_.pointer, gradient(p), width);
            state_backward<true>(second, offset, width, second_tape_.pointer, pool_gradient_.pointer, key);
            project_backward(second, offset, width, activities, dx1_.pointer);
        }
        if constexpr (!shallow) {
            state_backward<false>(first, 0, first_width, first_tape_.pointer, dx1_.pointer, key);
            project_backward(first, 0, first_width, frames_.pointer, nullptr);
        }
    }

    void step(int count, float lr, float readout_lr, bool measure_updates) {
        ++step_;
        const float m = 1.0f / (1.0f - std::pow(0.9f, float(step_)));
        const float v = 1.0f / (1.0f - std::pow(0.999f, float(step_)));
        adam<<<grid(trained_parameters()), threads>>>(master_.pointer, weights_.pointer, grad_.pointer,
            moment_.pointer, variance_.pointer, training_base_, trained_parameters(), gradient_scale * count,
            lr, readout_lr, m, v, std::log(fits::guard_frequency()), measure_updates, totals_.pointer);
    }

    Mode mode_;
    int batch_;
    std::uint32_t seed_, training_sample_{};
    std::uint64_t step_{};
    std::size_t training_base_;
    float lr_scale_;
    std::uint32_t progress_;
    Blas blas_;
    Data datasets_[2];
    Device<float> master_{parameter_count};
    Device<__half> weights_{half_entries}, frames_{ticks * (inputs+(RECALL_MODE==6))}, first_spikes_{shallow ? 1 : ticks * first_width};
    Device<__half> projected_{std::size_t(ticks) * tile_width}, current_gradient_;
    Device<float> pooled_{tile_width}, pool_gradient_{tile_width}, logits_{classes}, logits_gradient_{classes};
    Device<float> grad_, moment_, variance_, dx1_, frozen_features_;
    Device<CellTape> first_tape_, second_tape_;
    Device<Totals> totals_{1};
};

template<class T, class Call> T guarded(T error, Call&& call) {
    try {
        last_error.clear();
        return call();
    } catch (const std::exception& failure) {
        last_error = failure.what();
        return error;
    }
}

Model& state(void* handle) {
    if (!handle) throw std::invalid_argument("null FiTS model handle");
    return *static_cast<Model*>(handle);
}

}  // namespace

extern "C" void* shd_create(const char* name, int hidden, int steps, int features,
                            int output_classes, int batch, std::uint32_t seed) {
    return guarded<void*>(nullptr, [&] {
        if (!name || hidden != neuron_count || steps != ticks || features != inputs ||
            output_classes != classes || batch <= 0) throw std::invalid_argument("FiTS input or hidden size differs from compiled shape");
        const std::string mode(name);
        if (mode == "full") return new Model(Mode::full, batch, seed);
        if (mode == "full-readout") return new Model(Mode::readout, batch, seed);
        if (mode == "full-random") return new Model(Mode::random, batch, seed);
        throw std::invalid_argument("FiTS expects full, full-readout, or full-random");
    });
}

extern "C" int shd_upload(void* handle, const std::uint8_t* frames, const std::uint8_t* labels,
                          std::uint32_t count, int split) {
    return guarded(1, [&] { state(handle).upload(frames, labels, count, split); return 0; });
}

extern "C" int shd_epoch(void* handle, int split, const std::uint32_t* indices, std::uint32_t count,
                         int training, float lr, ShdMetrics* output) {
    return guarded(1, [&] {
        if (!output) throw std::invalid_argument("missing FiTS epoch metrics destination");
        *output = state(handle).epoch(split, indices, count, training != 0, lr);
        return 0;
    });
}

extern "C" std::size_t shd_weights(void* handle, float* out, std::size_t capacity) {
    return guarded(std::size_t{0}, [&] { return state(handle).weights(out, capacity); });
}

extern "C" int shd_restore(void* handle, const float* weights, std::size_t count) {
    return guarded(1, [&] { state(handle).restore(weights, count); return 0; });
}

extern "C" const char* shd_error() { return last_error.c_str(); }
extern "C" void shd_destroy(void* handle) { delete static_cast<Model*>(handle); }
