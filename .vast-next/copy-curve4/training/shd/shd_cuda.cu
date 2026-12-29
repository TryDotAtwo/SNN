#include "shd_cuda.hpp"
#include "shd_graph.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int block_size = 128;
constexpr float leak = 0.9130859375f;
constexpr float threshold = 1.0f;
constexpr float spike_readout_gain = 8.0f;
constexpr float beta1 = 0.9f;
constexpr float beta2 = 0.999f;
thread_local std::string last_error;

void check_cuda(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}

void check_blas(cublasStatus_t status, const char* call) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(call) + ": status " + std::to_string(status));
    }
}

#define SHD_CUDA(call) check_cuda((call), #call)
#define SHD_BLAS(call) check_blas((call), #call)

int grid_size(int n) { return (n + block_size - 1) / block_size; }

template <class T> class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr_) cudaFree(ptr_); }

    T* get() const { return ptr_; }

    void reserve(size_t count) {
        if (count <= capacity_) return;
        T* next = nullptr;
        SHD_CUDA(cudaMalloc(reinterpret_cast<void**>(&next), count * sizeof(T)));
        std::swap(ptr_, next);
        capacity_ = count;
        if (next) cudaFree(next);
    }

    void upload(const T* input, size_t count) {
        reserve(count);
        if (count) SHD_CUDA(cudaMemcpy(ptr_, input, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload(const std::vector<T>& input) { upload(input.data(), input.size()); }

    void zero(size_t count) {
        if (count) SHD_CUDA(cudaMemsetAsync(ptr_, 0, count * sizeof(T)));
    }

    void download(T* output, size_t count) const {
        if (count) SHD_CUDA(cudaMemcpy(output, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    T* ptr_ = nullptr;
    size_t capacity_ = 0;
};

class Blas {
public:
    Blas() { SHD_BLAS(cublasCreate(&handle_)); }
    ~Blas() { cublasDestroy(handle_); }
    cublasHandle_t get() const { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

struct Neighbor { int node; int parameter; };
struct Pair { int source; int target; };
struct EdgeRange { int begin; int end; };

// Precompute both traversal orders so BPTT never builds or rewrites a graph.
struct Connectivity {
    Buffer<int> in_offset, out_offset, partial_offset;
    Buffer<Neighbor> incoming, outgoing;
    Buffer<Pair> tied_edges;
    Buffer<EdgeRange> partial_edges;
    int partials = 0;

    void upload(const shd::Graph& graph, int hidden) {
        std::vector<int> in(hidden + 1), out(hidden + 1), param(graph.parameters + 1);
        for (const auto& edge : graph.edges) {
            if (edge.source < 0 || edge.source >= hidden || edge.target < 0 ||
                edge.target >= hidden || edge.parameter < 0 || edge.parameter >= graph.parameters) {
                throw std::runtime_error("invalid graph edge or parameter");
            }
            ++in[edge.target + 1];
            ++out[edge.source + 1];
            ++param[edge.parameter + 1];
        }
        for (int i = 1; i <= hidden; ++i) {
            in[i] += in[i - 1];
            out[i] += out[i - 1];
        }
        for (int i = 1; i <= graph.parameters; ++i) param[i] += param[i - 1];

        std::vector<int> in_next = in, out_next = out, param_next = param;
        std::vector<Neighbor> in_edges(graph.edges.size()), out_edges(graph.edges.size());
        std::vector<Pair> pairs(graph.edges.size());
        for (const auto& edge : graph.edges) {
            in_edges[in_next[edge.target]++] = {edge.source, edge.parameter};
            out_edges[out_next[edge.source]++] = {edge.target, edge.parameter};
            pairs[param_next[edge.parameter]++] = {edge.source, edge.target};
        }
        in_offset.upload(in);
        out_offset.upload(out);
        incoming.upload(in_edges);
        outgoing.upload(out_edges);
        tied_edges.upload(pairs);

        // Portal gains serve thousands of physical edges. Partition their reductions to
        // expose the same thread-level parallelism as the smaller tied Tensor weights.
        constexpr int edges_per_partial = 4;
        std::vector<EdgeRange> ranges;
        std::vector<int> partial_param(graph.parameters + 1);
        for (int p = 0; p < graph.parameters; ++p) {
            for (int edge = param[p]; edge < param[p + 1]; edge += edges_per_partial) {
                ranges.push_back({edge, std::min(edge + edges_per_partial, param[p + 1])});
            }
            partial_param[p + 1] = static_cast<int>(ranges.size());
        }
        partial_offset.upload(partial_param);
        partial_edges.upload(ranges);
        partials = static_cast<int>(ranges.size());
    }
};

struct Dataset {
    Buffer<uint8_t> frames, labels;
    uint32_t samples = 0;
};

struct EpochTotals { float loss; unsigned int correct; };

__global__ void gather_frames(const uint8_t* dataset, const uint32_t* indices, half* frames,
                              int valid, int batch, int ticks, int features) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * ticks * features) return;
    int feature = i % features;
    int sample = (i / features) % batch;
    int tick = i / (features * batch);
    unsigned char count = 0;
    if (sample < valid) {
        size_t offset = (static_cast<size_t>(indices[sample]) * ticks + tick) * features;
        count = dataset[offset + feature];
    }
    frames[i] = __float2half_rn(log1pf(static_cast<float>(count)));
}

__global__ void lif_step(const half* projection, const half* prev_u, const half* prev_spike,
                         half* u, half* spike, const half* recurrent, const half* bias,
                         const int* offset, const Neighbor* neighbors, int hidden, int cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    int n = i % hidden;
    float value = __half2float(projection[i]) + __half2float(bias[n]);
    if (prev_spike) {
        if (__half2float(prev_spike[i]) == 0.0f) value += leak * __half2float(prev_u[i]);
        const half* sample_spikes = prev_spike + i - n;
        const int end = offset[n + 1];
        for (int e = offset[n]; e < end; ++e) {
            Neighbor edge = neighbors[e];
            value = fmaf(__half2float(sample_spikes[edge.node]),
                         __half2float(recurrent[edge.parameter]), value);
        }
    }
    const half rounded = __float2half_rn(value);
    u[i] = rounded;
    spike[i] = __float2half_rn(__half2float(rounded) >= threshold ? 1.0f : 0.0f);
}

__global__ void pool_spikes(const half* spikes, half* pooled, int ticks, int cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    float sum = 0.0f;
    for (int t = 0; t < ticks; ++t) sum += __half2float(spikes[t * cells + i]);
    pooled[i] = __float2half_rn(sum * (spike_readout_gain / ticks));
}

__global__ void softmax(const float* logits, const half* bias, const uint8_t* labels,
                        const uint32_t* indices, half* gradient, EpochTotals* totals,
                        int classes, int valid, int batch) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    int shift = sample * classes;
    if (sample >= valid) {
        for (int c = 0; c < classes; ++c) gradient[shift + c] = __float2half_rn(0.0f);
        return;
    }
    int truth = labels[indices[sample]];
    float high = -CUDART_INF_F;
    int winner = 0;
    for (int c = 0; c < classes; ++c) {
        float logit = logits[shift + c] + __half2float(bias[c]);
        if (logit > high) {
            high = logit;
            winner = c;
        }
    }
    float sum = 0.0f;
    for (int c = 0; c < classes; ++c) {
        sum += expf(logits[shift + c] + __half2float(bias[c]) - high);
    }
    atomicAdd(&totals->loss, logf(sum) + high - logits[shift + truth] - __half2float(bias[truth]));
    if (winner == truth) atomicAdd(&totals->correct, 1u);
    for (int c = 0; c < classes; ++c) {
        float probability = expf(logits[shift + c] + __half2float(bias[c]) - high) / sum;
        gradient[shift + c] = __float2half_rn(probability - (c == truth ? 1.0f : 0.0f));
    }
}

__global__ void backward_step(const half* u, const half* spike, const half* next_delta,
                              half* delta, const half* direct, const half* recurrent,
                              const int* offset, const Neighbor* neighbors,
                              int hidden, int cells, float pool_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    int n = i % hidden;
    float spike_gradient = __half2float(direct[i]) * pool_scale;
    float membrane_gradient = 0.0f;
    if (next_delta) {
        // Detach the reset decision in the membrane derivative. Recurrent and readout
        // derivatives still use the same surrogate for the hard spike threshold.
        if (__half2float(spike[i]) == 0.0f) membrane_gradient = leak * __half2float(next_delta[i]);
        const half* sample_delta = next_delta + i - n;
        const int end = offset[n + 1];
        for (int e = offset[n]; e < end; ++e) {
            Neighbor edge = neighbors[e];
            spike_gradient = fmaf(__half2float(sample_delta[edge.node]),
                                  __half2float(recurrent[edge.parameter]), spike_gradient);
        }
    }
    float denominator = 1.0f + 5.0f * fabsf(__half2float(u[i]) - threshold);
    delta[i] = __float2half_rn(membrane_gradient + spike_gradient / (denominator * denominator));
}

__global__ void transpose_frames(const half* input, half* output, int hidden, int frames) {
    __shared__ half tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int step = 0; step < 32; step += 8) {
        if (x < hidden && y + step < frames) tile[threadIdx.y + step][threadIdx.x] = input[(y + step) * hidden + x];
    }
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int step = 0; step < 32; step += 8) {
        if (x < frames && y + step < hidden) output[(y + step) * frames + x] = tile[threadIdx.x][threadIdx.y + step];
    }
}

__device__ float block_sum(float value) {
    __shared__ float warp_totals[block_size / 32];
    for (int shift = 16; shift; shift /= 2) value += __shfl_down_sync(0xffffffff, value, shift);
    if ((threadIdx.x & 31) == 0) warp_totals[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < block_size / 32 ? warp_totals[threadIdx.x] : 0.0f;
        for (int shift = 16; shift; shift /= 2) value += __shfl_down_sync(0xffffffff, value, shift);
    }
    return value;
}

__global__ void gradient_recurrent_parts(const half* sparse_spikes, const half* sparse_delta,
                                         const EdgeRange* ranges, const Pair* pairs,
                                         float* partial, int frames, int batch) {
    const EdgeRange range = ranges[blockIdx.x];
    float sum = 0.0f;
    for (int e = range.begin; e < range.end; ++e) {
        Pair edge = pairs[e];
        const half* source = sparse_spikes + edge.source * frames;
        const half* target = sparse_delta + edge.target * frames;
        for (int f = threadIdx.x; f < frames - batch; f += block_size) {
            sum = fmaf(__half2float(source[f]), __half2float(target[f + batch]), sum);
        }
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

__global__ void gradient_recurrent_reduce(const float* partial, const int* offset,
                                          float* gradient, int count, float normalization) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    float sum = 0.0f;
    for (int i = offset[p]; i < offset[p + 1]; ++i) sum += partial[i];
    gradient[p] = sum * normalization;
}

__global__ void gradient_bias(const half* input, float* gradient, int input_size,
                              int stride, int offset_stride, float normalization) {
    const half* row = input + blockIdx.x * offset_stride;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += block_size) sum += __half2float(row[i * stride]);
    sum = block_sum(sum);
    if (threadIdx.x == 0) gradient[blockIdx.x] = sum * normalization;
}

__global__ void optimize(half* weights, const float* gradient, float* first, float* second,
                         uint8_t* changed, int count, int rec_start, int rec_end,
                         float lr_corrected, float eps_corrected) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = fminf(fmaxf(gradient[i], -1.0f), 1.0f);
    float m = beta1 * first[i] + (1.0f - beta1) * g;
    float v = beta2 * second[i] + (1.0f - beta2) * g * g;
    first[i] = m;
    second[i] = v;
    float old = __half2float(weights[i]);
    half updated = __float2half_rn(old - lr_corrected * m / (sqrtf(v) + eps_corrected));
    weights[i] = updated;
    if (i >= rec_start && i < rec_end && __half2float(updated) != old) changed[i - rec_start] = 1;
}

struct WeightLayout {
    int recurrent;
    int hidden_bias;
    int readout;
    int readout_bias;
    int total;

    WeightLayout(int hidden, int features, int classes, int recurrent_count)
        : recurrent(hidden * features), hidden_bias(recurrent + recurrent_count),
          readout(hidden_bias + hidden), readout_bias(readout + hidden * classes),
          total(readout_bias + classes) {}
};

class Trainer {
public:
    Trainer(const char* model, int hidden, int ticks, int features, int classes, int batch, uint32_t seed)
        : hidden_(hidden), ticks_(ticks), features_(features), classes_(classes), batch_(batch),
          cells_(hidden * batch), frames_(ticks * batch), graph_(shd::make_graph(model, hidden, seed)),
          layout_(hidden, features, classes, graph_.parameters) {
        connectivity_.upload(graph_, hidden_);
        input_.reserve(static_cast<size_t>(frames_) * features_);
        projection_.reserve(static_cast<size_t>(frames_) * hidden_);
        u_.reserve(static_cast<size_t>(frames_) * hidden_);
        spike_.reserve(static_cast<size_t>(frames_) * hidden_);
        delta_.reserve(static_cast<size_t>(frames_) * hidden_);
        delta_transposed_.reserve(static_cast<size_t>(frames_) * hidden_);
        if (graph_.parameters) spike_transposed_.reserve(static_cast<size_t>(frames_) * hidden_);
        rec_partial_.reserve(connectivity_.partials);
        pooled_.reserve(cells_);
        direct_.reserve(cells_);
        logits_.reserve(classes_ * batch_);
        logit_gradient_.reserve(classes_ * batch_);
        gradient_.reserve(layout_.total);
        first_.reserve(layout_.total);
        second_.reserve(layout_.total);
        changed_.reserve(graph_.parameters);
        totals_.reserve(1);
        initialize(seed);
    }

    void upload(const uint8_t* frames, const uint8_t* labels, uint32_t count, int split) {
        if (split < 0 || split > 1 || !frames || !labels || !count) throw std::invalid_argument("invalid SHD upload");
        for (uint32_t i = 0; i < count; ++i) {
            if (labels[i] >= classes_) throw std::invalid_argument("SHD label outside class range");
        }
        Dataset& set = datasets_[split];
        set.frames.upload(frames, static_cast<size_t>(count) * ticks_ * features_);
        set.labels.upload(labels, count);
        set.samples = count;
        indices_.reserve(count);
    }

    ShdMetrics epoch(int split, const uint32_t* indices, uint32_t count, bool training, float learning_rate) {
        if (split < 0 || split > 1 || !indices || !count || (training && split != 0)) {
            throw std::invalid_argument("invalid SHD epoch");
        }
        if (training && (!std::isfinite(learning_rate) || learning_rate <= 0.0f)) {
            throw std::invalid_argument("invalid SHD learning rate");
        }
        const Dataset& set = datasets_[split];
        for (uint32_t i = 0; i < count; ++i) {
            if (indices[i] >= set.samples) throw std::invalid_argument("SHD sample index out of range");
        }
        const auto started = std::chrono::steady_clock::now();
        indices_.upload(indices, count);
        totals_.zero(1);
        if (training) changed_.zero(graph_.parameters);
        for (uint32_t start = 0; start < count; start += batch_) {
            int valid = static_cast<int>(std::min(count - start, static_cast<uint32_t>(batch_)));
            forward(set, indices_.get() + start, valid);
            if (training) backward(valid, learning_rate);
        }
        EpochTotals totals{};
        totals_.download(&totals, 1);
        uint32_t changed = 0;
        if (training && graph_.parameters) {
            std::vector<uint8_t> updates(graph_.parameters);
            changed_.download(updates.data(), updates.size());
            changed = static_cast<uint32_t>(std::count(updates.begin(), updates.end(), uint8_t{1}));
        }
        if (!std::isfinite(totals.loss)) throw std::runtime_error("non-finite SHD loss");
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
        return {static_cast<double>(totals.loss) / count,
                static_cast<double>(totals.correct) / count,
                elapsed.count(), count, changed};
    }

    size_t get_weights(float* output, size_t capacity) const {
        size_t count = layout_.total;
        if (!output) return count;
        if (capacity < count) throw std::invalid_argument("SHD checkpoint buffer too short");
        std::vector<half> saved(count);
        weights_.download(saved.data(), saved.size());
        std::transform(saved.begin(), saved.end(), output, [](half w) { return __half2float(w); });
        return count;
    }

    void restore(const float* input, size_t count) {
        if (!input || count != static_cast<size_t>(layout_.total)) throw std::invalid_argument("SHD checkpoint size mismatch");
        std::vector<half> saved(count);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(input[i]) || fabsf(input[i]) > 65504.0f) {
                throw std::invalid_argument("SHD checkpoint contains invalid FP16 weight");
            }
            saved[i] = __float2half_rn(input[i]);
        }
        weights_.upload(saved);
        // A checkpoint captures the exact prediction weights. A resumed training run
        // starts a fresh optimizer because the checkpoint does not contain moments.
        reset_optimizer();
    }

private:
    void reset_optimizer() {
        first_.zero(layout_.total);
        second_.zero(layout_.total);
        step_ = 0;
    }

    void initialize(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const float input_scale = 0.9f / std::sqrt(static_cast<float>(features_));
        const float readout_scale = std::sqrt(2.0f / (hidden_ + classes_));
        std::vector<half> initial(layout_.total, __float2half_rn(0.0f));
        for (int i = 0; i < layout_.recurrent; ++i) {
            initial[i] = __float2half_rn(input_scale * normal(rng));
        }
        // Use an independent stream so all three architectures start from identical
        // input and readout matrices despite their different recurrent parameter counts.
        auto recurrent_rng = rng;
        std::normal_distribution<float> recurrent_normal(0.0f, 0.125f);
        std::vector<int> multiplicity(graph_.parameters);
        for (const auto& edge : graph_.edges) ++multiplicity[edge.parameter];
        for (int p = 0; p < graph_.parameters; ++p) {
            float value = multiplicity[p] > hidden_ ? shd::reference_portal_gain : recurrent_normal(recurrent_rng);
            initial[layout_.recurrent + p] = __float2half_rn(value);
        }
        for (int i = layout_.hidden_bias; i < layout_.readout; ++i) initial[i] = __float2half_rn(0.02f);
        for (int i = layout_.readout; i < layout_.readout_bias; ++i) {
            initial[i] = __float2half_rn(readout_scale * normal(rng));
        }
        weights_.upload(initial);
        reset_optimizer();
    }

    void gemm(cublasOperation_t a_op, cublasOperation_t b_op, int m, int n, int k,
              const half* a, int a_stride, const half* b, int b_stride, void* output,
              cudaDataType_t output_type, float scale = 1.0f) {
        constexpr float zero = 0.0f;
        SHD_BLAS(cublasGemmEx(blas_.get(), a_op, b_op, m, n, k, &scale, a, CUDA_R_16F,
                              a_stride, b, CUDA_R_16F, b_stride, &zero, output, output_type,
                              m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void forward(const Dataset& set, const uint32_t* indices, int valid) {
        gather_frames<<<grid_size(frames_ * features_), block_size>>>(
            set.frames.get(), indices, input_.get(), valid, batch_, ticks_, features_);
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, hidden_, frames_, features_, weights_.get(), hidden_,
             input_.get(), features_, projection_.get(), CUDA_R_16F);
        for (int tick = 0; tick < ticks_; ++tick) {
            int i = tick * cells_;
            lif_step<<<grid_size(cells_), block_size>>>(
                projection_.get() + i, tick ? u_.get() + i - cells_ : nullptr,
                tick ? spike_.get() + i - cells_ : nullptr, u_.get() + i, spike_.get() + i,
                weights_.get() + layout_.recurrent, weights_.get() + layout_.hidden_bias,
                connectivity_.in_offset.get(), connectivity_.incoming.get(), hidden_, cells_);
        }
        pool_spikes<<<grid_size(cells_), block_size>>>(spike_.get(), pooled_.get(), ticks_, cells_);
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, classes_, batch_, hidden_, weights_.get() + layout_.readout,
             classes_, pooled_.get(), hidden_, logits_.get(), CUDA_R_32F);
        softmax<<<grid_size(batch_), block_size>>>(
            logits_.get(), weights_.get() + layout_.readout_bias, set.labels.get(), indices,
            logit_gradient_.get(), totals_.get(), classes_, valid, batch_);
        SHD_CUDA(cudaGetLastError());
    }

    void backward(int valid, float learning_rate) {
        const float norm = 1.0f / valid;
        gemm(CUBLAS_OP_T, CUBLAS_OP_N, hidden_, batch_, classes_, weights_.get() + layout_.readout,
             classes_, logit_gradient_.get(), classes_, direct_.get(), CUDA_R_16F);
        gemm(CUBLAS_OP_N, CUBLAS_OP_T, classes_, hidden_, batch_, logit_gradient_.get(), classes_,
             pooled_.get(), hidden_, gradient_.get() + layout_.readout, CUDA_R_32F, norm);
        gradient_bias<<<classes_, block_size>>>(logit_gradient_.get(),
            gradient_.get() + layout_.readout_bias, batch_, classes_, 1, norm);
        for (int tick = ticks_ - 1; tick >= 0; --tick) {
            int i = tick * cells_;
            backward_step<<<grid_size(cells_), block_size>>>(
                u_.get() + i, spike_.get() + i, tick + 1 < ticks_ ? delta_.get() + i + cells_ : nullptr,
                delta_.get() + i, direct_.get(), weights_.get() + layout_.recurrent,
                connectivity_.out_offset.get(), connectivity_.outgoing.get(),
                hidden_, cells_, spike_readout_gain / ticks_);
        }
        gemm(CUBLAS_OP_N, CUBLAS_OP_T, hidden_, features_, frames_, delta_.get(), hidden_,
             input_.get(), features_, gradient_.get(), CUDA_R_32F, norm);
        dim3 tiles((hidden_ + 31) / 32, (frames_ + 31) / 32);
        dim3 threads(32, 8);
        transpose_frames<<<tiles, threads>>>(delta_.get(), delta_transposed_.get(), hidden_, frames_);
        gradient_bias<<<hidden_, block_size>>>(delta_transposed_.get(),
            gradient_.get() + layout_.hidden_bias, frames_, 1, frames_, norm);
        if (graph_.parameters) {
            transpose_frames<<<tiles, threads>>>(spike_.get(), spike_transposed_.get(), hidden_, frames_);
            gradient_recurrent_parts<<<connectivity_.partials, block_size>>>(
                spike_transposed_.get(), delta_transposed_.get(), connectivity_.partial_edges.get(),
                connectivity_.tied_edges.get(), rec_partial_.get(), frames_, batch_);
            gradient_recurrent_reduce<<<grid_size(graph_.parameters), block_size>>>(
                rec_partial_.get(), connectivity_.partial_offset.get(), gradient_.get() + layout_.recurrent,
                graph_.parameters, norm);
        }
        ++step_;
        float beta1_correction = 1.0f - std::pow(beta1, step_);
        float sqrt_beta2_correction = std::sqrt(1.0f - std::pow(beta2, step_));
        optimize<<<grid_size(layout_.total), block_size>>>(
            weights_.get(), gradient_.get(), first_.get(), second_.get(), changed_.get(), layout_.total,
            layout_.recurrent, layout_.hidden_bias, learning_rate * sqrt_beta2_correction / beta1_correction,
            1.0e-8f * sqrt_beta2_correction);
        SHD_CUDA(cudaGetLastError());
    }

    int hidden_, ticks_, features_, classes_, batch_, cells_, frames_;
    shd::Graph graph_;
    WeightLayout layout_;
    Blas blas_;
    Connectivity connectivity_;
    Dataset datasets_[2];
    Buffer<uint32_t> indices_;
    Buffer<EpochTotals> totals_;
    Buffer<half> input_, projection_, u_, spike_, delta_, delta_transposed_, spike_transposed_;
    Buffer<half> pooled_, direct_, logit_gradient_, weights_;
    Buffer<float> logits_, gradient_, first_, second_, rec_partial_;
    Buffer<uint8_t> changed_;
    int step_ = 0;
};

Trainer& trainer(void* handle) {
    if (!handle) throw std::invalid_argument("null SHD trainer");
    return *static_cast<Trainer*>(handle);
}

template <class R, class F> R ffi(R failure, F action) {
    last_error.clear();
    try {
        return action();
    } catch (const std::exception& error) {
        last_error = error.what();
    } catch (...) {
        last_error = "unknown SHD trainer error";
    }
    return failure;
}

}  // namespace

extern "C" void* shd_create(const char* model, int hidden, int ticks, int features,
                              int classes, int batch, uint32_t seed) {
    return ffi<void*>(nullptr, [&] {
        if (!model || hidden <= 0 || hidden > 4096 || ticks <= 0 || ticks > 2048 || features <= 0 ||
            features > 2048 || classes <= 1 || classes > 256 || batch <= 0 || batch > 256 ||
            int64_t(ticks) * batch * std::max(hidden, features) >= std::numeric_limits<int>::max() - block_size) {
            throw std::invalid_argument("invalid SHD dimensions");
        }
        return static_cast<void*>(new Trainer(model, hidden, ticks, features, classes, batch, seed));
    });
}

extern "C" int shd_upload(void* handle, const uint8_t* frames, const uint8_t* labels, uint32_t samples, int split) {
    return ffi(1, [&] { trainer(handle).upload(frames, labels, samples, split); return 0; });
}

extern "C" int shd_epoch(void* handle, int split, const uint32_t* indices, uint32_t count,
                          int training, float lr, ShdMetrics* out) {
    return ffi(1, [&] {
        if (!out) throw std::invalid_argument("null SHD metrics");
        *out = trainer(handle).epoch(split, indices, count, training != 0, lr);
        return 0;
    });
}

extern "C" size_t shd_weights(void* handle, float* out, size_t capacity) {
    return ffi<size_t>(0, [&] { return trainer(handle).get_weights(out, capacity); });
}

extern "C" int shd_restore(void* handle, const float* weights, size_t count) {
    return ffi(1, [&] { trainer(handle).restore(weights, count); return 0; });
}

extern "C" const char* shd_error() { return last_error.c_str(); }

extern "C" void shd_destroy(void* handle) { delete static_cast<Trainer*>(handle); }
