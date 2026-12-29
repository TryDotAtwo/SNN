#pragma once
#include "cube_rank.cuh"
// Included in shd_full_cuda.cu's anonymous namespace after Device<T>.
// PureC001 layout and loss from training/beam/cube_pure.rs. Every forward
// in a batch sees the same banks. Native BPTT supplies one dL/d(current)
// row per board. Only the optimizer consumes accumulated batch gradients.
namespace cube_train_io {
constexpr int batch = 32;
constexpr int stickers = 96;
constexpr int colors = 6;
constexpr int events = stickers * colors;
constexpr int regions = shape::regions_count;
constexpr int features = 2 * regions;
constexpr int actions = 36;
constexpr int outputs = actions + 1;
constexpr int pulse_ticks = 25;
constexpr int input_size = (events + 1) * regions;
constexpr int head_size = outputs * (features + 1);
constexpr float center = 1.6f;
constexpr float value_scale = 0.1f;
constexpr float value_bias = 0.45f;
constexpr float value_weight = 8.f;
constexpr unsigned full = 0xffffffffu;
static_assert(threads % 32 == 0 && batch == 32 && outputs == 37);
static_assert(regions == 998 && input_size == 575846 && head_size == 73889);

// One batch-wide projection hides the 48 indirectly indexed loads better
// than launching only 998 threads for a single board. Keep the same sum
// order as the Rust encoder and round exactly once at the pulse boundary.
__global__ void currents(const uint8_t* boards, const float* weights, half* pulse) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    const int sample = blockIdx.y;
    if (roi >= regions) return;
    const uint8_t* board = boards + sample * stickers;
    float x = weights[events * regions + roi];
    #pragma unroll
    for (int p = 0; p < stickers; ++p)
        x += weights[(p * colors + board[p]) * regions + roi];
    pulse[sample * regions + roi] = __float2half_rn(x);
}

__global__ void stamp(const half* pulse, half* external) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pulse_ticks * regions) return;
    const int tick = i / regions;
    external[i] = tick % beam_parent_pulse_interval == 0
        ? pulse[cube_shift::source(i % regions, tick)] : __float2half_rn(0.f);
}

// The same CTA reduction order as cube_head. The last output is the
// normalized value prediction, while the first 18 remain raw logits.
__global__ void predict(const float* head, const float* pooled, float* scores) {
    const int a = blockIdx.x;
    float sum = 0.f;
    for (int f = threadIdx.x; f < features; f += blockDim.x)
        sum = fmaf(head[a * features + f], pooled[f] - center, sum);
    __shared__ float partial[threads / 32];
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(full, sum, d);
    if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float y = head[outputs * features + a];
        #pragma unroll
        for (int w = 0; w < threads/32; ++w) y += partial[w];
        scores[a] = a == actions ? value_bias + value_scale * y : y;
    }
}

// Compute the 19 adjoints in registers per warp, then broadcast them to
// form 32 feature gradients. This avoids a separate short softmax launch.
// Save one copy of the output gradient and one centered feature row for Adam.
__global__ void backproject(const float* head, const float* pooled,
                            const float* scores, const float* targets,
                            float* saved_features, float* saved_grad, float* pooled_adjoint,
                            float rank_weight, float loss_weight) {
    const int lane = threadIdx.x & 31;
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    // 36 moves and a value need two register lanes per thread.
    // This experiment uses only cross entropy and the squared value loss.
    const int second=lane+32;
    float x=scores[lane],y=second<actions?scores[second]:-CUDART_INF_F;
    float peak=fmaxf(x,y);
    #pragma unroll
    for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d));
    float a=expf(x-peak),b=expf(y-peak),z=a+b;
    #pragma unroll
    for(int d=16;d;d>>=1) z+=__shfl_xor_sync(full,z,d);
    float g0=loss_weight*(a/z-targets[lane]);
    float g1=second<actions?b/z-targets[second]:0.f;
    if(second==actions) g1=value_weight*(scores[actions]-targets[actions])*value_scale;
    g1*=loss_weight;
    if(f<outputs)saved_grad[f]=f<32?g0:g1;
    float grad=0;
    #pragma unroll
    for(int i=0;i<outputs;i++){
        float da=__shfl_sync(full,i<32?g0:g1,i&31);
        if(f<features)grad=fmaf(da,head[i*features+f],grad);
    }
    if (f < features) {
        // pooled_adjoint may alias pooled. Each thread owns one element.
        saved_features[f] = pooled[f] - center;
        pooled_adjoint[f] = grad;
    }
}

struct Adam {
    float* weights;
    float* moment;
    float* variance;
    float c1, c2;

    __device__ __forceinline__ void apply(int i, float sum) const {
        const float g = sum * (1.f / batch);
        const float m = 0.9f * moment[i] + 0.1f * g;
        const float v = 0.999f * variance[i] + 0.001f * g * g;
        moment[i] = m;
        variance[i] = v;
        weights[i] -= (c1 * m) / (sqrtf(c2 * v) + 1.e-8f);
    }
};

// Lanes vote for the parents activating an event. Each warp then visits
// only these parents, in original order, for 32 neighboring ROI coefficients.
// Even weights absent from this batch must receive their zero-gradient Adam step.
template<bool SpikeInput>
__global__ void update_input(Adam adam, const uint8_t* boards, const float* spikes,
                             const float* drive_adj) {
    const int roi = blockIdx.x * blockDim.x + threadIdx.x;
    const int event = blockIdx.y;
    const int lane = threadIdx.x & 31;
    unsigned mask = full;
    if (event < events) {
        // A turn command does not describe the colours that actually fired.
        // Use the exact binary rollout, allowing silent or multi-spike sites.
        bool active;
        if constexpr (SpikeInput)
            active = spikes[lane * events + event] != 0.f;
        else
            active = boards[lane * stickers + event / colors] == event % colors;
        mask = __ballot_sync(full, active);
    }
    if (roi >= regions) return;
    float sum = 0.f;
    while (mask) {
        const int sample = __ffs(mask) - 1;
        sum += drive_adj[sample * regions + roi];
        mask &= mask - 1;
    }
    adam.apply(event * regions + roi, sum);
}

__global__ void update_head(Adam adam, const float* saved_features, const float* saved_grad, int rows) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (f > features) return;
    float sum = 0.f;
    #pragma unroll 8
    // Auxiliary rows already contain weighted adjoints. Adam divides by
    // the number of boards, not the number of readout times.
    for (int sample = 0; sample < rows; ++sample) {
        const float x = f == features ? 1.f : saved_features[sample * features + f];
        sum = fmaf(saved_grad[sample * outputs + a], x, sum);
    }
    adam.apply(f == features ? outputs * features + a : a * features + f, sum);
}

struct Bank {
    Device<float> weights, moment, variance;
    void bind(const float* src, int size) {
        weights.upload(src, size);
        moment.resize(size);
        variance.resize(size);
        moment.zero();
        variance.zero();
    }
    Adam adam(float c1, float c2) const {
        return {weights.get(), moment.get(), variance.get(), c1, c2};
    }
};
} // namespace cube_train_io

struct CubeTrainIO {
    Device<uint8_t> boards;
    Device<float> targets, scores;
    Device<float> drive;  // Optional single-parent scratch for hybrid_drive_adjoint.
    Device<half> pulses;
    Device<float> drive_adj, saved_features, saved_grad;
    cube_train_io::Bank input_bank, head_bank;
    float rank_weight = 0.f, aux_weight = 0.f;
    int rows = cube_train_io::batch;

    void bind(const float* input, const float* head, float aux) {
        namespace io = cube_train_io;
        if (!input || !head) throw std::invalid_argument("missing cube training banks");
        input_bank.bind(input, io::input_size);
        head_bank.bind(head, io::head_size);
        boards.resize(io::batch * io::stickers);
        targets.resize(io::batch * io::outputs);
        aux_weight = aux;
        rows = io::batch * (aux > 0.f ? 5 : 1);
        rank_weight = cube_rank::configured_weight();
        std::fprintf(stderr,"cube loss rank=%g aux=%g shift=%d\n",rank_weight,aux_weight,
                     int(cube_shift::enabled));
        scores.resize(rows * io::outputs);
        drive.resize(io::regions);
        pulses.resize(io::batch * io::regions);
        drive_adj.resize(io::batch * io::regions);
        saved_features.resize(rows * io::features);
        saved_grad.resize(rows * io::outputs);
    }

    void export_weights(float* input, float* head) const {
        input_bank.weights.download(input, cube_train_io::input_size);
        head_bank.weights.download(head, cube_train_io::head_size);
    }

    // All 32 boards must already be resident. Sample 0 projects the batch.
    void prepare(int sample, half* external) {
        namespace io = cube_train_io;
        if (sample == 0) {
            io::currents<<<dim3(grid(io::regions), io::batch), threads>>>(
                boards.get(), input_bank.weights.get(), pulses.get());
        }
        io::stamp<<<grid(io::pulse_ticks * io::regions), threads>>>(
            pulses.get() + sample * io::regions, external);
        CUDA_CHECK(cudaGetLastError());
    }

    void project(int sample, const float* pooled, float* pooled_adjoint, int horizon=0) {
        namespace io = cube_train_io;
        const int row = sample + horizon * io::batch;
        const int offset = row * io::outputs;
        io::predict<<<io::outputs, threads>>>(head_bank.weights.get(), pooled, scores.get() + offset);
        io::backproject<<<grid(io::features), threads>>>(head_bank.weights.get(), pooled,
            scores.get() + offset, targets.get() + sample * io::outputs,
            saved_features.get() + row * io::features, saved_grad.get() + offset, pooled_adjoint,
            rank_weight, horizon ? aux_weight * 0.25f : 1.f);
        CUDA_CHECK(cudaGetLastError());
    }

    float* drive_gradient(int sample) const {
        return drive_adj.get() + sample * cube_train_io::regions;
    }
    void save_drive(int sample, const float* drive_gradient_src) {
        float* dst = drive_gradient(sample);
        if (dst != drive_gradient_src)
            CUDA_CHECK(cudaMemcpyAsync(dst, drive_gradient_src, cube_train_io::regions * sizeof(float),
                                       cudaMemcpyDeviceToDevice));
    }

    void update(int step, float lr) {
        update_banks<false>(step, lr, nullptr);
    }

    // Must follow event_adjoint, which still needs the old input bank.
    void update_event(int step, float lr, const float* spikes) {
        update_banks<true>(step, lr, spikes);
    }

private:
    // One-based Adam step. Launch outside a replayed graph so c1 and c2 advance.
    template<bool SpikeInput>
    void update_banks(int step, float lr, const float* spikes) {
        namespace io = cube_train_io;
        if (step <= 0) throw std::invalid_argument("Adam step must be positive");
        const float c1 = lr / (1.f - std::pow(0.9f, float(step)));
        const float c2 = 1.f / (1.f - std::pow(0.999f, float(step)));
        io::update_input<SpikeInput><<<dim3(grid(io::regions), io::events + 1), threads>>>(
            input_bank.adam(c1, c2), boards.get(), spikes, drive_adj.get());
        io::update_head<<<dim3(grid(io::features + 1), io::outputs), threads>>>(
            head_bank.adam(c1, c2), saved_features.get(), saved_grad.get(), rows);
        CUDA_CHECK(cudaGetLastError());
    }
};
