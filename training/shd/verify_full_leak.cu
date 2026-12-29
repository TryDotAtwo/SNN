#include "full_backward.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace shape = shd::full;
using full_shd::LeakMode;
using full_shd::ThresholdMode;
constexpr int ticks = 3;
constexpr float scale = 1024.f;
constexpr double epsilon = 1.e-6;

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

float rounded(float value) { return __half2float(__float2half_rn(value)); }

double smooth_spike(double margin) {
    return margin / (1. + 5. * std::abs(margin));
}

double local_loss(const float* raw, const float* error, double cutoff, double leak, double perturbed_leak) {
    // At the nominal coefficient the exogenous input reproduces the tape.
    // Freeze each original hard reset while perturbing the leak.
    double before = 0., after = 0., loss = 0.;
    for (int t = 0; t < ticks; ++t) {
        const double current = raw[t] - leak * before;
        const double pre = perturbed_leak * after + current;
        loss += error[t] * smooth_spike(pre - cutoff);
        const bool kept = raw[t] < cutoff;
        before = kept ? raw[t] : 0.;
        after = kept ? pre : 0.;
    }
    return loss;
}

void require_near(double actual, double expected, double tolerance, const char* test, int i) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * (1. + std::abs(expected))) {
        std::fprintf(stderr, "%s[%d]: got %.12g, expected %.12g\n", test, i, actual, expected);
        throw std::runtime_error("leak gradient check failed");
    }
}

void verify(LeakMode mode, bool cpu_only) {
    const auto graph = shape::make_graph();
    const int count = full_shd::leak_count(mode);
    std::vector<float> master(count), cutoffs(full_shd::threshold_modules);
    const float leak_values[] = {0.5f, 0.75f, 0.875f, 0.9375f};
    const float threshold_values[] = {0.625f, 0.875f, 1.125f, 1.5f};
    const bool frozen_thresholds = mode == LeakMode::PerModule;
    for (int i = 0; i < count; ++i) master[i] = leak_values[i % 4] + 0.00004f;
    for (int i = 0; i < int(cutoffs.size()); ++i) cutoffs[i] = threshold_values[(i + i / 4) % 4] + 0.00004f;

    std::vector<half> voltage(std::size_t(ticks) * shape::neurons);
    std::vector<float> regional_error(ticks * shape::regions_count);
    std::vector<double> numeric(count), analytic(count), quantized_adjoint(count);
    for (int i = 0; i < int(regional_error.size()); ++i)
        regional_error[i] = float(i % 11 - 1) / 128.f;
    const float pattern[] = {-0.25f, 0.25f, 0.625f, 0.875f, 1.f, 1.125f, 1.5f};
    for (int i = 0; i < shape::neurons; ++i) {
        const int module = full_shd::threshold_module(i);
        const int index = mode == LeakMode::Shared ? 0 : module;
        const float cutoff = frozen_thresholds ? rounded(cutoffs[module]) : shape::threshold;
        const float leak = rounded(master[index]);
        float raw[ticks], error[ticks];
        for (int t = 0; t < ticks; ++t) {
            raw[t] = pattern[(i + t * 5) % 7];
            error[t] = regional_error[t * shape::regions_count + graph.neuron_roi[i]];
            voltage[std::size_t(t) * shape::neurons + i] = __float2half_rn(raw[t]);
        }
        numeric[index] += (local_loss(raw, error, cutoff, leak, leak + epsilon)
                         - local_loss(raw, error, cutoff, leak, leak - epsilon)) / (2. * epsilon);
        double d_u = 0.;
        float d_u_scaled = 0.f;
        for (int t = ticks - 1; t > 0; --t) {
            const float slope = full_shd::surrogate_slope(raw[t] - cutoff);
            const bool kept = raw[t] < cutoff;
            d_u = error[t] * slope + (kept ? leak * d_u : 0.);
            const float distance = 1.f + 5.f * std::abs(raw[t] - cutoff);
            d_u_scaled = (scale * error[t]) / (distance * distance) + (kept ? leak * d_u_scaled : 0.f);
            const float previous_voltage = raw[t - 1] < cutoff ? raw[t - 1] : 0.f;
            analytic[index] += d_u * previous_voltage;
            quantized_adjoint[index] += d_u_scaled * previous_voltage / scale;
            d_u_scaled = rounded(d_u_scaled);
        }
    }
    for (int i = 0; i < count; ++i) require_near(analytic[i], numeric[i], 8.e-6, "CPU continuous leak", i);
    std::printf("CPU finite differences through fixed hard resets passed for %d leak coefficient(s)\n", count);
    if (cpu_only) return;

    const auto targets = full_shd::backward_targets(graph);
    Device<shape::TensorTile> d_tiles(graph.tensors.size());
    Device<shape::CudaPair> d_pairs(graph.cuda_pairs.size());
    Device<uint16_t> d_roi(graph.neuron_roi.size());
    Device<full_shd::TensorTargets> d_targets(targets.size());
    Device<half> d_voltage(voltage.size()), d_delta(voltage.size());
    Device<float> d_error(regional_error.size()), d_leaks(master.size()), d_cutoffs(cutoffs.size());
    Device<float> d_weights(shape::parameters), d_grad(shape::parameters), d_leak_grad(count);
    Device<float> d_partials(full_shd::threshold_partials_count);
    d_tiles.upload(graph.tensors.data());
    d_pairs.upload(graph.cuda_pairs.data());
    d_roi.upload(graph.neuron_roi.data());
    d_targets.upload(targets.data());
    d_voltage.upload(voltage.data());
    d_error.upload(regional_error.data());
    d_leaks.upload(master.data());
    d_cutoffs.upload(cutoffs.data());
    // Zero recurrent weights isolate the membrane path. Use a null threshold
    // partial output in both cases, even with nonuniform frozen thresholds.
    d_weights.clear();
    d_grad.clear();
    d_partials.clear();
    const full_shd::BackwardLayout layout{d_tiles.data, d_pairs.data, d_roi.data, d_targets.data};
    const full_shd::Thresholds thresholds = frozen_thresholds
        ? full_shd::Thresholds{ThresholdMode::PerModule, d_cutoffs.data} : full_shd::Thresholds{};
    for (int sample = 0; sample < 2; ++sample) {
        check(full_shd::backward(layout, d_voltage.data, d_error.data, d_weights.data, d_delta.data, d_grad.data,
                                 ticks, scale, nullptr, thresholds, nullptr, {mode, d_leaks.data}, d_partials.data));
    }
    check(full_shd::reduce_leak_gradients(d_partials.data, d_leak_grad.data, mode));
    std::vector<float> result(count);
    d_leak_grad.download(result.data());
    for (int i = 0; i < count; ++i)
        require_near(result[i], 2. * quantized_adjoint[i], 2.e-5, "CUDA leak gradient", i);
    check(full_shd::reduce_leak_gradients(d_partials.data, d_leak_grad.data, mode));
    d_leak_grad.download(result.data());
    if (std::any_of(result.begin(), result.end(), [](float g) { return g != 0.f; }))
        throw std::runtime_error("CUDA leak reduction did not clear batch partials");
    std::printf("CUDA backward and batch reset passed for %d leak coefficient(s)\n", count);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
        if (argc != 1 && !cpu_only) throw std::invalid_argument("usage: verify_full_leak [--cpu-only]");
        verify(LeakMode::Shared, cpu_only);
        verify(LeakMode::PerModule, cpu_only);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "%s\n", ex.what());
        return 1;
    }
    return 0;
}
