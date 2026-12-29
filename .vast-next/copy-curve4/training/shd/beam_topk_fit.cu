#include "beam_topk_fit.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr unsigned threads = 256;
constexpr unsigned norm_parts = 32;
constexpr size_t batch_frontiers = 256;
constexpr float move_scale = 16.0f;
constexpr float initial_rate = 0.003f;
constexpr float prior_strength = 0.1f;
constexpr float beta1 = 0.9f;
constexpr float beta2 = 0.999f;
constexpr uint8_t masked_distance = 255;
thread_local std::string fit_error;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
}

size_t feature_elements(size_t rows, size_t cols) {
    if (rows > std::numeric_limits<size_t>::max() / sizeof(float) / cols)
        throw std::invalid_argument("top-K feature matrix is too large");
    return rows * cols;
}

class DeviceFloats {
public:
    explicit DeviceFloats(size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(float)),
              "allocate top-K readout buffer");
    }
    DeviceFloats(const DeviceFloats&) = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;
    ~DeviceFloats() { cudaFree(data_); }
    float* get() const { return data_; }
private:
    float* data_ = nullptr;
};

class Blas {
public:
    Blas() { check(cublasCreate(&handle_), "create top-K cuBLAS handle"); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    ~Blas() { cublasDestroy(handle_); }
    cublasHandle_t get() const { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
};

struct Choice {
    uint32_t state;
    uint8_t distance;
    std::vector<uint32_t> rows;
};

struct Frontier {
    uint32_t begin;
    uint32_t end;
    std::vector<Choice> choices;
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
};

std::vector<Frontier> build_frontiers(const uint32_t* offsets, uint32_t count,
                                      const uint32_t* state_ids, const uint8_t* distances,
                                      uint32_t width) {
    std::vector<Frontier> result;
    for (uint32_t layer = 0; layer < count; ++layer) {
        const uint32_t begin = offsets[layer], end = offsets[layer + 1];
        Frontier frontier{begin, end, {}, {}};
        bool goal = false;
        for (uint32_t row = begin; row < end; ++row) {
            const uint8_t distance = distances[row];
            if (distance == masked_distance) continue;
            if (distance == 0) goal = true;
            const auto existing = std::find_if(frontier.choices.begin(), frontier.choices.end(),
                [&](const Choice& choice) { return choice.state == state_ids[row]; });
            if (existing == frontier.choices.end()) {
                frontier.choices.push_back({state_ids[row], distance, {row}});
            } else {
                if (existing->distance != distance)
                    throw std::invalid_argument("duplicate top-K state has unequal exact distances");
                existing->rows.push_back(row);
            }
        }
        if (goal || frontier.choices.size() <= width) continue;

        std::vector<uint8_t> ordered;
        ordered.reserve(frontier.choices.size());
        for (const auto& choice : frontier.choices) ordered.push_back(choice.distance);
        std::nth_element(ordered.begin(), ordered.begin() + width - 1, ordered.end());
        const uint8_t cutoff = ordered[width - 1];
        const bool cutoff_ties_split = std::count_if(ordered.begin(), ordered.end(),
            [&](uint8_t distance) { return distance <= cutoff; }) > width;
        for (uint32_t i = 0; i < frontier.choices.size(); ++i) {
            const uint8_t good = frontier.choices[i].distance;
            if (good > cutoff) continue;
            for (uint32_t j = 0; j < frontier.choices.size(); ++j) {
                const uint8_t bad = frontier.choices[j].distance;
                // A split tie can be on either side of the cutoff. Its members
                // are interchangeable; enforce only strict exact-distance order.
                if (bad > cutoff || (cutoff_ties_split && good < cutoff && bad == cutoff))
                    frontier.pairs.emplace_back(i, j);
            }
        }
        if (!frontier.pairs.empty()) result.push_back(std::move(frontier));
    }
    if (result.empty()) throw std::invalid_argument("no supervised top-K boundaries");
    return result;
}

__global__ void feature_norm_parts(const float* features, float* sums,
                                   uint32_t rows, uint32_t cols) {
    const uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= cols) return;
    float sum = 0.0f;
    for (uint32_t row = blockIdx.y; row < rows; row += norm_parts) {
        const float value = features[size_t(row) * cols + column];
        sum = fmaf(value, value, sum);
    }
    sums[size_t(blockIdx.y) * cols + column] = sum;
}

__global__ void finish_feature_norms(const float* sums, float* norms,
                                     uint32_t rows, uint32_t cols) {
    const uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= cols) return;
    float sum = 0.0f;
    for (unsigned part = 0; part < norm_parts; ++part)
        sum += sums[size_t(part) * cols + column];
    norms[column] = sqrtf(sum / rows);
}

__global__ void update_readout(float* weights, float* moment, float* variance,
                               const float* gradient, const float* initial, const float* norms,
                               uint32_t cols, float rate, float correct_m, float correct_v) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    // Parameterize the Adam step in moves per unit-RMS feature, retaining
    // the original head weights and feature matrix in their native units.
    const float norm = fmaxf(norms[i], 0.02f);
    const float native_scale = move_scale * norm;
    const float g = gradient[i] / norm
                  + prior_strength * native_scale * (weights[i] - initial[i]);
    const float m = beta1 * moment[i] + (1.0f - beta1) * g;
    const float v = beta2 * variance[i] + (1.0f - beta2) * g * g;
    moment[i] = m;
    variance[i] = v;
    weights[i] -= rate * (m / correct_m) / (sqrtf(v / correct_v) + 1.0e-8f) / native_scale;
}

double frontier_gradient(const Frontier& frontier, uint32_t batch_begin, const float* scores,
                          float* derivative, std::vector<uint32_t>& winners, double batch_scale) {
    winners.clear();
    for (const auto& choice : frontier.choices) {
        uint32_t winner = choice.rows.front() - batch_begin;
        for (uint32_t row : choice.rows) {
            const uint32_t index = row - batch_begin;
            if (!std::isfinite(scores[index]))
                throw std::runtime_error("non-finite top-K readout score");
            if (scores[index] < scores[winner]) winner = index;
        }
        winners.push_back(winner);
    }

    double loss = 0.0;
    const double pair_scale = batch_scale / frontier.pairs.size();
    for (const auto& [good, bad] : frontier.pairs) {
        const uint32_t positive = winners[good], negative = winners[bad];
        const double delta = move_scale * (double(scores[positive]) - scores[negative]);
        const double exp_neg_abs = std::exp(-std::abs(delta));
        const double slope = (delta >= 0 ? 1.0 : exp_neg_abs) / (1.0 + exp_neg_abs);
        const auto value = float(slope * pair_scale);
        derivative[positive] += value;
        derivative[negative] -= value;
        loss += std::max(0.0, delta) + std::log1p(exp_neg_abs);
    }
    return loss / frontier.pairs.size();
}

void fit(const float* features, uint32_t rows, uint32_t cols,
         const std::vector<Frontier>& frontiers, const float* initial, uint32_t epochs,
         float* weights_by_epoch, double* loss_by_epoch, uint64_t* pairs_by_epoch) {
    const auto bytes = feature_elements(rows, cols) * sizeof(float);
    const auto weights_bytes = size_t(cols) * sizeof(float);
    const unsigned blocks = (cols + threads - 1) / threads;
    const DeviceFloats data(feature_elements(rows, cols)), weights(cols), prior(cols), norms(cols),
                       moment(cols), variance(cols), gradient(cols), scores(rows), derivatives(rows);
    check(cudaMemcpy(data.get(), features, bytes, cudaMemcpyHostToDevice), "upload top-K features");
    check(cudaMemcpy(weights.get(), initial, weights_bytes, cudaMemcpyHostToDevice),
          "upload initial top-K weights");
    check(cudaMemcpy(prior.get(), weights.get(), weights_bytes, cudaMemcpyDeviceToDevice),
          "copy top-K prior weights");
    check(cudaMemset(moment.get(), 0, weights_bytes), "clear top-K moment");
    check(cudaMemset(variance.get(), 0, weights_bytes), "clear top-K variance");
    {
        const DeviceFloats sums(feature_elements(norm_parts, cols));
        feature_norm_parts<<<dim3(blocks, norm_parts), threads>>>(data.get(), sums.get(), rows, cols);
        finish_feature_norms<<<blocks, threads>>>(sums.get(), norms.get(), rows, cols);
        check(cudaGetLastError(), "compute top-K feature norms");
    }

    const Blas blas;
    std::vector<float> host_scores(rows), host_derivatives(rows);
    std::vector<uint32_t> winners;
    constexpr float one = 1.0f, zero = 0.0f;
    uint64_t updates = 0;
    for (uint32_t epoch = 0; epoch < epochs; ++epoch) {
        double loss = 0.0;
        uint64_t pairs = 0;
        const float progress = float(epoch) / std::max(1u, epochs - 1);
        const float rate = initial_rate * (1.0f - 0.75f * progress);
        for (size_t left = 0; left < frontiers.size(); left += batch_frontiers) {
            const size_t right = std::min(left + batch_frontiers, frontiers.size());
            const uint32_t begin = frontiers[left].begin;
            const uint32_t count = frontiers[right - 1].end - begin;
            const float* batch = data.get() + size_t(begin) * cols;
            check(cublasSgemv(blas.get(), CUBLAS_OP_T, int(cols), int(count), &one, batch, int(cols),
                              weights.get(), 1, &zero, scores.get(), 1), "predict top-K scores");
            check(cudaMemcpy(host_scores.data(), scores.get(), count * sizeof(float),
                             cudaMemcpyDeviceToHost), "download top-K scores");
            std::fill_n(host_derivatives.begin(), count, 0.0f);
            const double batch_scale = 1.0 / (right - left);
            for (size_t layer = left; layer < right; ++layer) {
                loss += frontier_gradient(frontiers[layer], begin, host_scores.data(),
                                          host_derivatives.data(), winners, batch_scale);
                pairs += frontiers[layer].pairs.size();
            }
            check(cudaMemcpy(derivatives.get(), host_derivatives.data(), count * sizeof(float),
                             cudaMemcpyHostToDevice), "upload top-K score gradients");
            check(cublasSgemv(blas.get(), CUBLAS_OP_N, int(cols), int(count), &one, batch, int(cols),
                              derivatives.get(), 1, &zero, gradient.get(), 1), "backpropagate top-K scores");
            ++updates;
            const float correct_m = 1.0f - std::pow(beta1, double(updates));
            const float correct_v = 1.0f - std::pow(beta2, double(updates));
            update_readout<<<blocks, threads>>>(weights.get(), moment.get(), variance.get(),
                gradient.get(), prior.get(), norms.get(), cols, rate, correct_m, correct_v);
            check(cudaGetLastError(), "update top-K readout");
        }
        float* checkpoint = weights_by_epoch + size_t(epoch) * cols;
        check(cudaMemcpy(checkpoint, weights.get(), weights_bytes, cudaMemcpyDeviceToHost),
              "download top-K readout checkpoint");
        if (!std::isfinite(loss) ||
            !std::all_of(checkpoint, checkpoint + cols, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite top-K readout training result");
        loss_by_epoch[epoch] = loss / frontiers.size();
        pairs_by_epoch[epoch] = pairs;
    }
}

}  // namespace

extern "C" int beam_fit_readout_topk(
    const float* features, uint32_t rows, uint32_t cols,
    const uint32_t* frontiers, uint32_t frontier_count,
    const uint32_t* state_ids, const uint8_t* distances, const float* initial,
    uint32_t width, uint32_t epochs, float* weights_by_epoch,
    double* loss_by_epoch, uint64_t* pairs_by_epoch) {
    try {
        constexpr auto int_max = unsigned(std::numeric_limits<int>::max());
        if (!features || !rows || !cols || !frontiers || !frontier_count || !state_ids ||
            !distances || !initial || !width || !epochs || !weights_by_epoch || !loss_by_epoch ||
            !pairs_by_epoch || rows > int_max || cols > int_max || frontier_count > rows)
            throw std::invalid_argument("invalid top-K readout fit input");
        feature_elements(epochs, cols);
        if (frontiers[0] != 0 || frontiers[frontier_count] != rows)
            throw std::invalid_argument("top-K frontier offsets must cover the feature rows");
        for (uint32_t layer = 0; layer < frontier_count; ++layer)
            if (frontiers[layer] > frontiers[layer + 1])
                throw std::invalid_argument("top-K frontier offsets must be monotonic");
        if (!std::all_of(initial, initial + cols, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("non-finite initial top-K readout");
        auto layers = build_frontiers(frontiers, frontier_count, state_ids, distances, width);
        fit(features, rows, cols, layers, initial, epochs, weights_by_epoch,
            loss_by_epoch, pairs_by_epoch);
        fit_error.clear();
        return 0;
    } catch (const std::exception& error) {
        fit_error = error.what();
        return 1;
    }
}

extern "C" const char* beam_topk_fit_error() { return fit_error.c_str(); }
