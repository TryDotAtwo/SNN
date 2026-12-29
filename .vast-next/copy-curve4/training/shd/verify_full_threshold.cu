#include "full_backward.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace shape = shd::full;
using full_shd::ThresholdMode;
constexpr int ticks = 2;
constexpr float scale = 1024.f;
constexpr double step = 1.e-6;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* data = nullptr;
    std::size_t count;
    explicit Device(std::size_t n) : count(n) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data); }
    void upload(const T* src) { check(cudaMemcpy(data, src, count * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(T* dst) { check(cudaMemcpy(dst, data, count * sizeof(T), cudaMemcpyDeviceToHost)); }
    void clear() { check(cudaMemset(data, 0, count * sizeof(T))); }
};

double smooth_spike(double margin) {
    return margin / (1. + 5. * std::abs(margin));
}

void require_near(double actual, double expected, double tolerance, const char* test, int i) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * (1. + std::abs(expected))) {
        std::fprintf(stderr, "%s[%d]: got %.12g, expected %.12g\n", test, i, actual, expected);
        throw std::runtime_error("threshold gradient check failed");
    }
}

void verify(ThresholdMode mode, bool cpu_only) {
    const auto graph = shape::make_graph();
    const int count = full_shd::threshold_count(mode);
    std::vector<float> master(count);
    const float thresholds[] = {0.75f, 1.f, 1.125f, 1.375f};
    for (int i = 0; i < count; ++i) master[i] = thresholds[i % 4] + 0.00004f;

    std::vector<half> voltage(std::size_t(ticks) * shape::neurons);
    std::vector<float> regional_error(ticks * shape::regions_count);
    std::vector<double> numeric(count), analytic(count);
    for (int i = 0; i < int(regional_error.size()); ++i)
        regional_error[i] = float(i % 11 - 2) / 128.f;
    const float pre_reset[] = {0.5f, 0.75f, 0.875f, 1.f, 1.125f, 1.375f, 1.5f};
    for (int tick = 0; tick < ticks; ++tick) {
        for (int i = 0; i < shape::neurons; ++i) {
            const int index = mode == ThresholdMode::Shared ? 0 : full_shd::threshold_module(i);
            const half tape = __float2half_rn(pre_reset[(i + tick) % 7]);
            voltage[std::size_t(tick) * shape::neurons + i] = tape;
            const float cutoff = __half2float(__float2half_rn(master[index]));
            const float margin = __half2float(tape) - cutoff;
            const float error = regional_error[tick * shape::regions_count + graph.neuron_roi[i]];
            // Derivative of a continuous surrogate at the FP16 forward point.
            // The forward's binary spike, cast, and detached reset stay discrete.
            numeric[index] += error * (smooth_spike(margin - step) - smooth_spike(margin + step)) / (2. * step);
            analytic[index] -= error * full_shd::surrogate_slope(margin);
        }
    }
    for (int i = 0; i < count; ++i) require_near(analytic[i], numeric[i], 7.e-6, "CPU surrogate", i);
    std::printf("CPU finite differences passed for %d threshold(s)\n", count);
    if (cpu_only) return;

    const auto targets = full_shd::backward_targets(graph);
    Device<shape::TensorTile> d_tiles(graph.tensors.size());
    Device<shape::CudaPair> d_pairs(graph.cuda_pairs.size());
    Device<uint16_t> d_roi(graph.neuron_roi.size());
    Device<full_shd::TensorTargets> d_targets(targets.size());
    Device<half> d_voltage(voltage.size()), d_delta(voltage.size());
    Device<float> d_error(regional_error.size()), d_master(master.size());
    Device<float> d_weights(shape::parameters), d_grad(shape::parameters), d_threshold_grad(count);
    Device<float> d_partials(full_shd::threshold_partials_count);
    d_tiles.upload(graph.tensors.data());
    d_pairs.upload(graph.cuda_pairs.data());
    d_roi.upload(graph.neuron_roi.data());
    d_targets.upload(targets.data());
    d_voltage.upload(voltage.data());
    d_error.upload(regional_error.data());
    d_master.upload(master.data());
    // Zero recurrent weights leave leak and hard-reset paths in dV/dV, with
    // no outgoing spike adjoints other than readout in the reference above.
    d_weights.clear();
    d_grad.clear();
    d_partials.clear();
    const full_shd::BackwardLayout layout{d_tiles.data, d_pairs.data, d_roi.data, d_targets.data};
    for (int sample = 0; sample < 2; ++sample) {
        check(full_shd::backward(layout, d_voltage.data, d_error.data, d_weights.data, d_delta.data,
                                 d_grad.data, ticks, scale, nullptr, {mode, d_master.data}, d_partials.data));
    }
    check(full_shd::reduce_threshold_gradients(d_partials.data, d_threshold_grad.data, mode));
    std::vector<float> result(count);
    d_threshold_grad.download(result.data());
    for (int i = 0; i < count; ++i) require_near(result[i], 2. * numeric[i], 2.e-5, "CUDA threshold gradient", i);
    check(full_shd::reduce_threshold_gradients(d_partials.data, d_threshold_grad.data, mode));
    d_threshold_grad.download(result.data());
    if (std::any_of(result.begin(), result.end(), [](float g) { return g != 0.f; }))
        throw std::runtime_error("CUDA threshold reduction did not clear batch partials");
    std::printf("CUDA backward and batch reset passed for %d threshold(s)\n", count);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
        if (argc != 1 && !cpu_only) throw std::invalid_argument("usage: verify_full_threshold [--cpu-only]");
        verify(ThresholdMode::Shared, cpu_only);
        verify(ThresholdMode::PerModule, cpu_only);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
    return 0;
}
