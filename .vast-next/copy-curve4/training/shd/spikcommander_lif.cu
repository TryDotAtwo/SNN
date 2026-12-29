#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

namespace {
constexpr float kReset = 0.5f;
constexpr float kThreshold = 1.0f;
constexpr float kDecay = 0.5f;
constexpr float kPiOverTwo = 1.5707963267948966f;
constexpr int kThreads = 128;

template<bool SaveVoltage>
__global__ void lif_forward_kernel(const float* input, float* spikes, float* voltage, int ticks, int lanes) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    float v = kReset;
    for (int i = lane, t = 0; t < ticks; ++t, i += lanes) {
        const float pre = v - (v - kReset) * kDecay + input[i];
        const bool spike = pre >= kThreshold;
        spikes[i] = spike;
        if constexpr (SaveVoltage) voltage[i] = pre;
        v = spike ? kReset : pre;
    }
}

__global__ void lif_backward_kernel(const float* upstream, const float* voltage, float* grad,
                                    int ticks, int lanes, float alpha) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    float next = 0.0f;
    const float atan_scale = alpha * kPiOverTwo;
    for (int i = (ticks - 1) * lanes + lane, t = ticks - 1; t >= 0; --t, i -= lanes) {
        const float pre = voltage[i];
        const float a = atan_scale * (pre - kThreshold);
        const float from_spike = upstream[i] * (0.5f * alpha / (1.0f + a * a));
        next = from_spike + (pre < kThreshold ? kDecay * next : 0.0f);
        grad[i] = next;
    }
}
}

void spik_lif_cuda_forward(const at::Tensor& input, at::Tensor& output, at::Tensor& voltage) {
    const c10::cuda::CUDAGuard guard(input.device());
    const int ticks = input.size(0);
    const int lanes = input.numel() / ticks;
    const int blocks = (lanes + kThreads - 1) / kThreads;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (voltage.defined()) {
        lif_forward_kernel<true><<<blocks, kThreads, 0, stream>>>(
            input.const_data_ptr<float>(), output.mutable_data_ptr<float>(),
            voltage.mutable_data_ptr<float>(), ticks, lanes);
    } else {
        lif_forward_kernel<false><<<blocks, kThreads, 0, stream>>>(
            input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), nullptr, ticks, lanes);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void spik_lif_cuda_backward(const at::Tensor& upstream, const at::Tensor& voltage, at::Tensor& grad, float alpha) {
    const c10::cuda::CUDAGuard guard(upstream.device());
    const int ticks = upstream.size(0);
    const int lanes = upstream.numel() / ticks;
    const int blocks = (lanes + kThreads - 1) / kThreads;
    lif_backward_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        upstream.const_data_ptr<float>(), voltage.const_data_ptr<float>(),
        grad.mutable_data_ptr<float>(), ticks, lanes, alpha);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
