// Full end-to-end coupled-map study. Built instead of the SHD executable.
#include "shd_full_cuda.cu"
#include "fits_dynamics.cuh"
#ifdef SHD_SPIKE_IO
#include <mma.h>
#endif
#ifdef SHD_MEMORY
#include "memory_series.hpp"
#elif defined(SHD_HIDDEN_RING)
#include "hidden_ring.hpp"
#else
#include "chaos_series.hpp"
#endif
#include <fstream>
#include <iomanip>
#include <memory>
namespace {
using namespace chaos;
constexpr int R = shape::regions_count;
static_assert(full_shd::inference_bin_ticks == 2 && R == 998 && T <= ticks);
struct Core {
    float m[6][D][D], v[12][D], pos[D][D];
};
struct Decoder {
    float a[H][3 * D], b[H], out[K][H], bias[K];
};
struct Net {
    Core c;
    Decoder d;
};
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
template <int W>
__device__ float sumlane(float a) {
#pragma unroll
    for (int k = W / 2; k; k /= 2) a += __shfl_xor_sync(~0u, a, k, W);
    return a;
}
__device__ float activation(float x) { return x * sigmoid(x); }
__device__ float actgrad(float x) {
    float s = sigmoid(x);
    return s * (1 + x * (1 - s));
}
__device__ int neighbor(int s, int q, int n) {
    return q == 0 ? s : (q == 1 ? (s + n - 1) % n : (s + 1) % n);
}
#ifdef SHD_MEMORY
#include "memory_head.cuh"
#else
template <bool Back>
__global__ void forecast(int n, const Net* p, const float* f, const float* sample, float* out,
                         Net* grad, float* df) {
    int h = threadIdx.x % H, s = (blockIdx.x * blockDim.x + threadIdx.x) / H;
    if (s >= n) return;
    const Decoder& a = p->d;
    float pre = a.b[h];
    for (int q = 0; q < 3; q++) {
        int src = neighbor(s, q, n);
#pragma unroll
        for (int i = 0; i < D; i++) pre = fmaf(a.a[h][q * D + i], f[src * D + i], pre);
    }
    float act = activation(pre), dh = 0;
#pragma unroll
    for (int k = 0; k < K; k++) {
        float y = sumlane<H>(act * a.out[k][h]) + a.bias[k];
        if constexpr (Back) {
            float err = (y - (sample[s * (D + K) + D + k] - .6f) * 3.f) / n;
            if (h == 0) atomicAdd(&grad->d.bias[k], err);
            atomicAdd(&grad->d.out[k][h], err * act);
            dh += err * a.out[k][h];
        } else if (!h)
            out[s * K + k] = .6f + y / 3.f;
    }
    if constexpr (Back) {
        dh *= actgrad(pre);
        atomicAdd(&grad->d.b[h], dh);
        for (int q = 0; q < 3; q++) {
            int src = neighbor(s, q, n);
#pragma unroll
            for (int i = 0; i < D; i++) {
                atomicAdd(&grad->d.a[h][q * D + i], dh * f[src * D + i]);
                float d = sumlane<H>(dh * a.a[h][q * D + i]);
                if (!h) atomicAdd(df + src * D + i, d);
            }
        }
    }
}
#endif
__global__ void optimize(float* x, float* g, float* m, float* v, int count, float lr, float a,
                         float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float r = fmaxf(-1.f, fminf(1.f, g[i] / Batch));
    g[i] = 0;
    m[i] = .9f * m[i] + .1f * r;
    v[i] = .999f * v[i] + .001f * r * r;
    x[i] -= lr * a * m[i] / (sqrtf(b * v[i]) + 1e-7f);
}
// One pulse per observation and stream. Under 998 streams, use balanced
// replication over regions. Only 1024 requires a second pulse on shared ROIs.
template <bool Back>
__global__ void stimulus(int n, const float* sample, const float* gains, half* ext, const float* adj,
                         float* dg) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= T * R) return;
    int r = id % R, t = id / R, s = (t % 2) ? r + R : r % n;
#ifdef SHD_MEMORY
    float x = (r<n*D && t%2==0 && t/2<D)? 2.5f*sample[(r/D)*(D+K)+t/2]:0;
#else
    float x = s < n ? .1f + 2.5f * sample[s * (D + K) + t / 2] : 0;
#endif
    if constexpr (!Back)
        ext[id] = __float2half(x * gains[r % bands]);
    else if (x != 0)
        atomicAdd(dg + r % bands, x * adj[id] / loss_scale);
}
#ifndef SHD_MEMORY
__device__ int copies(int s, int n) { return s >= R ? 1 : (R - 1 - s) / n + 1; }
__global__ void gather_rate(int n, const float* spikes, float* f, const float* scale) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * D) return;
    int s = id / D, t = id % D;
    float z = 0;
    for (int r = s % R; r < R; r += n) z += spikes[t * R + r] * (scale ? scale[r] : 1.f);
    f[id] = z / copies(s, n) - .5f;
}
__global__ void scatter_rate(int n, const float* df, const shape::Region* roi, float* error,
                             const float* scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * R) return;
    int r = i % R, t = i / R / 2, s = r % n;
    float d = df[s * D + t] / copies(s, n);
    if (r + R < n) d += df[(r + R) * D + t];
    error[i] = d * readout_gain * (scale ? scale[r] : 1.f) / (2.f * roi[r].cells);
}
#endif
__global__ void disable_modules(float* threshold, const unsigned char* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < full_shd::threshold_modules && mask[i]) threshold[i] = 32768.f;
}
struct ChaosNative {
#ifdef SHD_MAST_TOPOLOGY
    void route_stats() {
        std::vector<unsigned> plan(full_shd::native_plan_words());
        a.plan_.download(plan.data(),plan.size());
        int count[2]={}; double sum[2]={};
        for(int i=0;i<shape::warps;i++)for(int j=0;j<64;j++){
            unsigned v=plan[i*full_shd::transport_plan_stride+4+j],far=v>>31;
            for(unsigned shift:{0u,10u,20u}){
                unsigned q=(v>>shift)&(shift==20?1u:1023u);
                if(q){count[far]++;sum[far]+=shift==20?(far?.25:1.):double(q)/64.;}
            }
        }
        printf("effective local %d mean %.6f far %d mean %.6f\n",count[0],sum[0]/std::max(1,count[0]),count[1],sum[1]/std::max(1,count[1]));
    }
#endif
#ifdef SHD_ABLATE
    void ablate(int mode){
        auto w=state();
        int nz=0,local=0,remote=0;
        for(int i=0;i<shape::parameters;i++){
            int j=i%shape::slab_stride;
            bool remove=((mode&1)&&j<shape::tensor_bias_offset)
              || ((mode&2)&&j>=shape::cuda_weight_offset&&j<shape::cuda_bias_offset)
              || ((mode&4)&&j>=shape::cuda_return_offset);
            if(remove){nz+=w[i]!=0;w[i]=0;}
        }
        if(mode&32)std::fill_n(w.data()+a.input_offset(),bands,0.f);
        if(mode&64)std::fill_n(w.data()+a.legacy_count_+R,R,0.f);
        restore(w);
        std::vector<unsigned> plan(full_shd::native_plan_words());
        a.plan_.download(plan.data(),plan.size());
        for(int i=0;i<shape::warps;i++)for(int k=0;k<64;k++){
            auto &q=plan[i*full_shd::transport_plan_stride+4+k];
            if(!(q&0x1fffffu))continue;
            bool far=(q>>31)!=0;
#ifdef SHD_EI
            auto rec=plan.data()+i*full_shd::transport_plan_stride;
            if(full_shd::ei_local(((q>>21)&1023u)+(far?0:rec[2]),rec))continue;
#endif
            if(mode&(far?16:8)){
                (far?remote:local)++;
                q&=~0x1fffffu;
            }
        }
        a.plan_.upload(plan.data(),plan.size());
        printf("cut %d localWeights %d localRoutes %d remoteRoutes %d\n",mode,nz,local,remote);
    }
#endif
#ifdef SHD_CRITICAL
    float* critical_weights(){return a.weights_.get()+parameters;}
#endif
#ifdef SHD_MAST_STREAM
    void continuous(int,const float*,float*,float*,float*);
#endif
    FullModel a;
    Device<float> scale;
    Device<unsigned char> mask;
#ifdef SHD_CELL_IO
    void joint(int i, const float* x, float* y, float* p, float* g, bool train);
#ifdef SHD_SPIKE_IO
#ifdef SHD_EPISODES
    Device<half2> io_cache;
#ifdef SHD_ARCH_STREAM
    void stream_check(int tag);
#ifdef SHD_CAPACITY
    void capacity(int tag);
#endif
#endif
    void episodes(int first,int size,const float*x,float*y,float*p,uint32_t*bits,const uint32_t*map,const half*hp,int mode);
#endif
    void fast_io(int i,const float*x,float*y,float*p,uint32_t*bits,const uint32_t*map,const half*hp,int mode);
#endif
#endif
#ifdef SHD_TRACE
    auto tape_ptr(){return a.tape_.get();}
    auto regions_ptr(){return a.regions_.get();}
    auto cutoffs(){return a.thresholds();}
#endif
    void apply_mask() {
        if (mask.get())
            disable_modules<<<grid(full_shd::threshold_modules), threads>>>(
                a.weights_.get() + parameters, mask.get());
    }
    void setup_half(int divisor=2) {
        if(divisor!=2&&divisor!=4)throw std::runtime_error("population divisor");
        // Keep the first half of each region's Tensor ring and the lower
        // CUDA group in every pair. All portal cells remain connected.
        const auto graph = shape::make_graph();
        std::vector<float> ratios(R);
        std::vector<unsigned char> disabled(full_shd::threshold_modules, 0);
        int active = 0;
        for (int r = 0; r < R; r++) {
            const auto& q = graph.regions[r];
            int first = q.first_tile % shape::tiles_per_warp;
            int keep = (first+q.tiles+divisor-1)/divisor-(first+divisor-1)/divisor;
            int offset=q.first_pair%shape::pairs_per_warp;
            int live_pairs=(2*(offset+q.pairs)+divisor-1)/divisor-(2*offset+divisor-1)/divisor;
            int base = q.warp * full_shd::thresholds_per_warp;
            for (int j = keep; j < q.tiles; j++) disabled[base + first + j] = 1;
            for (int j = 0; j < q.pairs; j++)
                disabled[base + shape::tiles_per_warp + 2 * (q.first_pair % shape::pairs_per_warp + j) +
                         1] = 1;
            for(int j=live_pairs;j<q.pairs;j++)
                disabled[base+shape::tiles_per_warp+2*(offset+j)]=1;
            int live = keep * shape::tile_cells + live_pairs * shape::lanes;
            if (!live || disabled[full_shd::threshold_module(q.portal_cell)])
                throw std::runtime_error("lost region");
            active += live;
            ratios[r] = float(q.cells) / live;
        }
        if (divisor * active != shape::neurons) throw std::runtime_error("incorrect active population");
        std::printf("active %d\n",active);
        mask.upload(disabled.data(), disabled.size());
        scale.upload(ratios.data(), ratios.size());
        apply_mask();
    }
    explicit ChaosNative(bool half_size = false) : a(parse_mode("full-adaptive"), Batch, 1) {
        if (half_size) setup_half();
#ifdef SHD_FLOW
        else if(auto d=std::getenv("ACTIVE_DIV"))setup_half(std::atoi(d));
#endif
        a.tape_.resize(size_t(T) * shape::neurons);
        a.final_v_.resize(shape::neurons);
        a.final_spikes_.resize(shape::neurons);
        a.features_.resize(T/2 * R);
        a.gradient_.zero();
        a.threshold_partials_.zero();
        a.leak_partials_.zero();
        a.changed_.zero();
        a.materialize();
    }
    void prep() {
        a.prepare_inference_parameters();
        a.inference_counts_.resize(T/2 * R);
    }
    void encode(int n, const float* x, float* f, bool train) {
        stimulus<false><<<grid(T * R), threads>>>(n, x, a.weights_.get() + a.input_offset(),
                                                  a.external_.get(), nullptr, nullptr);
        if (train) {
            CUDA_CHECK(full_shd::native_forward(
                a.native_weights(), a.plan_.get(), a.boxes_.get(), a.final_v_.get(),
                a.final_spikes_.get(), T, a.external_.get(), a.tape_.get(), nullptr, a.thresholds(),
                a.leaks(), a.dynamics(), a.dynamics_tape(), a.transport()));
            pool_spikes<true, 2><<<(T/2) * R, threads>>>(a.tape_.get(), a.regions_.get(), a.features_.get(),
                                                     a.thresholds(), 0);
        } else {
            CUDA_CHECK(full_shd::native_inference(
                a.native_weights(), a.plan_.get(), a.boxes_.get(), T, a.external_.get(),
                a.inference_counts_.get(), a.threshold_access_, a.inference_thresholds_.get(),
                a.leak_access_, a.inference_leaks_.get(), nullptr, true));
            CUDA_CHECK(full_shd::normalize_inference_counts(a.inference_counts_.get(), a.regions_.get(),
                                                            T, readout_gain, a.features_.get()));
        }
        gather_rate<<<grid(n * D), threads>>>(n, a.features_.get(), f, scale.get());
    }
    void back(int n, const float* x, const float* df) {
        scatter_rate<<<grid(T * R), threads>>>(n, df, a.regions_.get(), a.regional_error_.get(),
                                               scale.get());
        a.backward_adaptive({a.tiles_.get(), a.pairs_.get(), a.roi_.get(), a.targets_.get()}, T);
        stimulus<true><<<grid(T * R), threads>>>(n, x, nullptr, nullptr, a.current_adjoint_.get(),
                                                 a.gradient_.get() + a.input_offset());
    }
    void step(float lr) {
        a.optimizer_step(true, Batch, lr);
        apply_mask();
        a.invalidate_inference_parameters();
    }
    std::vector<float> state() {
        std::vector<float> x(a.weight_count_);
        a.weights_.download(x.data(), x.size());
        return x;
    }
    void restore(const std::vector<float>& x) {
        a.weights_.upload(x.data(), x.size());
        a.effective_ready_ = false;
        a.invalidate_inference_parameters();
        a.materialize();
    }
};

// Warp subgroups run independent copies of the same trained encoder. On the
// backward launch, replay the deterministic encoder and differentiate its tape.
__device__ float broadcast16(float x, int i) { return __shfl_sync(~0u, x, i, D); }
__device__ float mv(const Core& c, int m, int l, float x) {
    float y = 0;
#pragma unroll
    for (int i = 0; i < D; i++) y = fmaf(c.m[m][l][i], broadcast16(x, i), y);
    return y;
}
template <bool Back, int Matrices>
struct Derived {
    float a[Back ? Matrices : 1][D], b[12];
    __device__ float rev(const Core& c, int m, int l, float x, float g) {
        float dx = 0;
#pragma unroll
        for (int i = 0; i < D; i++) {
            a[m][i] += g * broadcast16(x, i);
            dx += c.m[m][i][l] * broadcast16(g, i);
        }
        return dx;
    }
    __device__ void flush(Core& dc, int l) {
        for (int i = 0; i < Matrices; i++)
            for (int j = 0; j < D; j++) atomicAdd(&dc.m[i][l][j], a[i][j]);
        for (int i = 0; i < 12; i++)
            if (b[i] != 0) atomicAdd(&dc.v[i][l], b[i]);
    }
};
template <bool Back, bool Fits>
__device__ void spiking(const Core& c, Core* dc, const float* x, int l, float* f, const float* df) {
    float h = 0, sp = 0, bins = 0;
    fits::State st = {};
    fits::Tape tape[T];
    float prev[T], volts[T], last[T];
    float beta = sigmoid(c.v[7][l]);
    auto co = fits::coefficients(c.v[2][l], c.v[3][l], c.v[4][l], c.v[5][l], c.v[6][l]);
    for (int t = 0; t < T; t++) {
        if constexpr (Back) {
            prev[t] = sp;
            last[t] = h;
        }
        float input = (t % 2 == 0 ? x[t / 2] : 0.f) * c.v[0][l] + c.v[1][l] + mv(c, 0, l, sp);
        if constexpr (Fits) {
            fits::Tape q;
            sp = fits::advance(co, input, st, q);
            if constexpr (Back) tape[t] = q;
        } else {
            float u = beta * h + input;
            if constexpr (Back) volts[t] = u;
            sp = float(u >= 1);
            h = u - sp;
        }
        if constexpr (!Back) {
            bins += sp * c.v[8][l];
            if (t % 2 == 1) {
                float y = sumlane<D>(bins);
                if (l == 0) f[t / 2] = y - .5f;
                bins = 0;
            }
        }
    }
    if constexpr (Back) {
        Derived<true, 1> g = {};
        fits::ParameterGrad param = {};
        fits::State carry = {};
        float gs = 0, gv = 0;
        for (int t = T - 1; t >= 0; t--) {
            float dy = df[t / 2];
            g.b[8] += dy * (t == T - 1 ? sp : prev[t + 1]);
            gs += dy * c.v[8][l];
            float du;
            if constexpr (Fits)
                du = fits::backward(co, tape[t], gs, carry, param);
            else {
                float surrogate = fmaxf(0, 2.f * (1 - 2 * fabsf(volts[t] - 1)));
                du = gv + (gs - gv) * surrogate;
                g.b[7] += du * last[t] * beta * (1 - beta);
                gv = du * beta;
                g.b[1] += du;
            }
            if (t % 2 == 0) g.b[0] += du * x[t / 2];
            gs = g.rev(c, 0, l, prev[t], du);
        }
        if constexpr (Fits) {
            g.b[1] = param.bias;
            g.b[2] = param.frequency;
            g.b[3] = param.beta1;
            g.b[4] = param.beta2;
            g.b[5] = param.lambda1;
            g.b[6] = param.lambda2;
        }
        g.flush(*dc, l);
    }
}
template <bool Back>
__device__ void gru(const Core& c, Core* dc, const float* x, int l, float* f, const float* df,float initial=0) {
    float h = 0, prev[T/2], z[T/2], r[T/2], u[T/2];
    h=initial;
    for (int t = 0; t < T/2; t++) {
#ifdef SHD_MEMORY
float in = t<D ? 3 * x[t] : 0;
#else
float in = 3 * (x[t] - .6f);
#endif
        prev[t] = h;
        z[t] = sigmoid(mv(c, 0, l, h) + in * c.v[0][l] + c.v[3][l]);
        r[t] = sigmoid(mv(c, 1, l, h) + in * c.v[1][l] + c.v[4][l]);
        u[t] = tanhf(mv(c, 2, l, h * r[t]) + in * c.v[2][l] + c.v[5][l]);
        h = z[t] * h + (1 - z[t]) * u[t];
#ifdef SHD_MEMORY
        if(!Back && t>=4) f[(t-4)*D+l]=h;
#endif
    }
#ifdef SHD_MEMORY
    if constexpr(Back){
        Derived<true, 3> g = {};
        float d=0;
        for(int t=T/2-1;t>=0;t--){
            if(t>=4)d+=df[(t-4)*D+l];
#else
    if constexpr (!Back)
        f[l] = h;
    else {
        Derived<true, 3> g = {};
        float d = df[l];
        for (int t = D - 1; t >= 0; t--) {
#endif
            float du = d * (1 - z[t]) * (1 - u[t] * u[t]);
            float dz = d * (prev[t] - u[t]) * z[t] * (1 - z[t]);
            float dm = g.rev(c, 2, l, prev[t] * r[t], du);
            float dr = dm * prev[t] * r[t] * (1 - r[t]);
            #ifdef SHD_MEMORY
float in = t<D ? 3 * x[t] : 0;
#else
float in = 3 * (x[t] - .6f);
#endif
            g.b[0] += in * dz;
            g.b[1] += in * dr;
            g.b[2] += in * du;
            g.b[3] += dz;
            g.b[4] += dr;
            g.b[5] += du;
            d = d * z[t] + dm * r[t] + g.rev(c, 0, l, prev[t], dz) + g.rev(c, 1, l, prev[t], dr);
        }
        g.flush(*dc, l);
    }
}
// A single causal attention layer only requires the final query.
template <bool Back>
__device__ void attention(const Core& c, Core* dc, const float* x, int l, float* f, const float* df,bool temporal=false) {
    float a[D], norm[D], k[D], v[D], prob[D], q = 0, final = 0, top = -1e30f;
    for (int t = D - 1; t >= 0; t--) {
        float embed = (x[temporal?t*D+l:t] - .6f) * 3 * c.v[0][l] + c.pos[t][l] + c.v[1][l];
        float d = embed - sumlane<D>(embed) / D;
        norm[t] = rsqrtf(sumlane<D>(d * d) / D + 1e-5f);
        a[t] = d * norm[t];
        if (t == D - 1) {
            q = mv(c, 0, l, a[t]);
            final = embed;
        }
        k[t] = mv(c, 1, l, a[t]);
        v[t] = mv(c, 2, l, a[t]);
        prob[t] = .25f * sumlane<D>(q * k[t]);
        top = fmaxf(top, prob[t]);
    }
    float den = 0, ctx = 0;
    for (int t = 0; t < D; t++) {
        prob[t] = expf(prob[t] - top);
        den += prob[t];
        ctx += v[t] * prob[t];
    }
    ctx /= den;
    float y = final + mv(c, 3, l, ctx), z = mv(c, 4, l, y) + c.v[2][l];
    if constexpr (!Back)
        f[l] = y + mv(c, 5, l, activation(z)) + c.v[3][l];
    else {
        Derived<true, 6> g = {};
        float dz = g.rev(c, 5, l, activation(z), df[l]) * actgrad(z);
        g.b[2] = dz;
        g.b[3] = df[l];
        float dy = df[l] + g.rev(c, 4, l, y, dz);
        float dctx = g.rev(c, 3, l, ctx, dy), dq = 0;
        for (int t = 0; t < D; t++) {
            float p = prob[t] / den;
            float ds = .25f * p * sumlane<D>(dctx * (v[t] - ctx));
            dq += ds * k[t];
            float da = g.rev(c, 1, l, a[t], ds * q) + g.rev(c, 2, l, a[t], p * dctx);
            if (t == D - 1) da += g.rev(c, 0, l, a[t], dq);
            float dx = norm[t] * (da - (sumlane<D>(da) + a[t] * sumlane<D>(da * a[t])) / D);
            if (t == D - 1) dx += dy;
            g.b[0] += dx * (x[temporal?t*D+l:t] - .6f) * 3;
            g.b[1] += dx;
            atomicAdd(&dc->pos[t][l], dx);
        }
        g.flush(*dc, l);
    }
}
template <int Model, bool Back>
__global__ void baseline(int n, const Net* p, Net* grad, const float* input, float* f,
                         const float* df) {
    int l = threadIdx.x % D, s = (blockIdx.x * blockDim.x + threadIdx.x) / D;
    if (s >= n) return;
    const float* x = input + s * (D + K);
#ifdef SHD_MEMORY
    f+=s*D*K;df+=s*D*K;
#else
    f += s * D;
    df += s * D;
#endif
    if constexpr (Model < 3) spiking<Back, Model == 1>(p->c, &grad->c, x, l, f, df);
    if constexpr (Model == 3) gru<Back>(p->c, &grad->c, x, l, f, df);
#ifdef SHD_MAST
    if constexpr (Model == 4) attention<Back>(p->c, &grad->c, x, l, f+(K-1)*D, df+(K-1)*D);
#else
    if constexpr (Model == 4) attention<Back>(p->c, &grad->c, x, l, f, df);
#endif
}

const char* names[] = {"SNN", "FiTS", "LIF", "GRU", "Transformer"};
Net init_net(int id) {
    Net net = {};
    std::normal_distribution<float> normal;
    std::mt19937 g(1);
    for (auto& row : net.d.a)
        for (auto& v : row) v = normal(g) * .15f;
    for (auto& row : net.d.out)
        for (auto& v : row) v = normal(g) * .17f;
    Core& c = net.c;
    if (id == 0) return net;
    for (int j = 0; j < (id < 3 ? 1 : id == 3 ? 3 : 6); j++)
        for (auto& row : c.m[j])
            for (float& v : row) v = normal(g) * (id < 3 ? .025f : .16f);
    for (int i = 0; i < D; i++) {
        if (id < 3) {
            c.v[0][i] = .42f + i * .115f;
            c.v[1][i] = .045f * normal(g);
            if (id == 1) {
                c.v[2][i] = -.5f + .17f * i;
                c.v[3][i] = .25f * normal(g);
                c.v[4][i] = .25f * normal(g);
            } else
                c.v[7][i] = .15f * i - .35f;
            c.v[8][i] = 1.f / D;
        } else if (id == 3) {
            for (int j = 0; j < 3; j++) c.v[j][i] = .75f * normal(g);
            c.v[3][i] = i * .18f - 1.5f;
        } else {
            c.v[0][i] = .6f * normal(g);
            for (int j = 0; j < D; j++) c.pos[j][i] = .28f * normal(g);
        }
    }
    return net;
}
#ifdef SHD_MEMORY
#include "memory_quality.hpp"
#else
struct Quality {
    double r2[K], rmse[K];
    double score() const { return rmse[0] * rmse[0] + rmse[1] * rmse[1]; }
};
Quality quality(const std::vector<float>& data, const std::vector<float>& y) {
    Quality a = {};
    int count = y.size() / K;
    for (int k = 0; k < K; k++) {
        double m = 0, v = 0, se = 0;
        for (int i = 0; i < count; i++) {
            double z = data[i * (D + K) + D + k], d = y[i * K + k] - z;
            m += z;
            v += z * z;
            se += d * d;
        }
        if (!std::isfinite(se)) throw std::runtime_error("nonfinite loss");
        a.rmse[k] = std::sqrt(se / count);
        a.r2[k] = 1 - se / (v - m * m / count);
    }
    return a;
}
#endif
struct Runner {
    int n, id;
    Device<Net> p{1}, grad{1}, m{1}, v{1};
    Device<float> f, df, x, out;
    std::unique_ptr<ChaosNative> native;
    Net initial, best;
    std::vector<float> orig, trained;
    Runner(int n, int id, bool half_size = false)
#ifdef SHD_MEMORY
        : n(n), id(id), f(n * D*K), df(n * D*K), x(n * (D + K) * Ntrain), out(n * K * Ntest) {
#else
        : n(n), id(id), f(n * D), df(n * D), x(n * (D + K) * Ntrain), out(n * K * Ntest) {
#endif
        initial = init_net(id);
        p.upload(&initial, 1);
        grad.zero();
        m.zero();
        v.zero();
        if (id == 0) {
            native.reset(new ChaosNative(half_size));
            orig = native->state();
        }
    }
    template <bool Back>
    void smaller(float* sample) {
        const int g = grid(n * D);
#define RUN_SMALL(M) \
    baseline<M, Back><<<g, threads>>>(n, p.get(), grad.get(), sample, f.get(), df.get())
        switch (id) {
            case 1:
                RUN_SMALL(1);
                break;
            case 2:
                RUN_SMALL(2);
                break;
            case 3:
                RUN_SMALL(3);
                break;
            case 4:
                RUN_SMALL(4);
                break;
        }
#undef RUN_SMALL
    }
    void action(int i, bool train) {
        float* sample = x.get() + size_t(i) * n * (D + K);
        if (native)
            native->encode(n, sample, f.get(), train);
        else
            smaller<false>(sample);
        if (!train) {
            forecast<false><<<grid(n * H), threads>>>(n, p.get(), f.get(), sample,
                                                      out.get() + i * n * K, nullptr, nullptr);
        } else {
            df.zero();
            forecast<true>
                <<<grid(n * H), threads>>>(n, p.get(), f.get(), sample, nullptr, grad.get(), df.get());
            if (native)
                native->back(n, sample, df.get());
            else
                smaller<true>(sample);
        }
    }
    double train(const std::vector<float>& data, int epoch) {
        x.upload(data.data(), data.size());
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < Ntrain; i++) {
            action(i, true);
            if ((i + 1) % Batch == 0) {
                int step = ((epoch - 1) * Ntrain + i + 1) / Batch;
                float mult = epoch > 12 ? .35f : 1.f;
                constexpr int count = sizeof(Net) / sizeof(float);
                optimize<<<grid(count), threads>>>(
                    reinterpret_cast<float*>(p.get()), reinterpret_cast<float*>(grad.get()),
                    reinterpret_cast<float*>(m.get()), reinterpret_cast<float*>(v.get()), count,
                    .003f * mult, 1.f / (1 - std::pow(.9f, step)), 1.f / (1 - std::pow(.999f, step)));
                if (native) native->step(.0003f * mult);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    Quality evaluate(const std::vector<float>& data, double* time = nullptr) {
        int count = data.size() / (n * (D + K));
        x.upload(data.data(), data.size());
        if (native) native->prep();
        cudaEvent_t a, b;
        if (time) {
            for (int i = 0; i < 8; i++) action(i, false);
            CUDA_CHECK(cudaEventCreate(&a));
            CUDA_CHECK(cudaEventCreate(&b));
            CUDA_CHECK(cudaEventRecord(a));
        }
        for (int i = 0; i < count; i++) action(i, false);
        if (time) {
            CUDA_CHECK(cudaEventRecord(b));
            CUDA_CHECK(cudaEventSynchronize(b));
            float elapsed = 0;
            CUDA_CHECK(cudaEventElapsedTime(&elapsed, a, b));
            *time = elapsed * 1000. / count;
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
        std::vector<float> y(size_t(count) * n * K);
        out.download(y.data(), y.size());
#ifdef SHD_MEMORY
        if(std::getenv("MEMORY_PROBE")) probe(data,y);
#endif
        return quality(data, y);
    }
    void capture() {
        p.download(&best, 1);
        if (native) trained = native->state();
    }
    void restore() {
        p.upload(&best, 1);
        if (native) native->restore(trained);
    }
};
size_t changes(const float* a, const float* b, int n) {
    size_t z = 0;
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(b[i])) throw std::runtime_error("nonfinite checkpoint");
        z += (a[i] != b[i]);
    }
    return z;
}
#ifdef SHD_TRACE
#include "memory_trace.cuh"
#endif
void measure(int n, int id, bool half_size = false, bool last = false) {
    Ring ring(n);
#if defined(SHD_HIDDEN_RING) && !defined(SHD_MEMORY)
    ring.last = last;
#endif
    const std::string label =
        std::string(names[id]) + (half_size ? "half" : "") + (last ? "_last" : "");
#ifdef SHD_MEMORY
    const std::string file="out/"+std::to_string(task)+"_"+std::to_string(chaos::load)+"_"+label;
    double exponent=task;
    if(std::getenv("MEMORY_PROBE")){
        Runner r(n,id,half_size);
        std::ifstream F(file+".bin",std::ios::binary);
        F.read(reinterpret_cast<char*>(&r.best),sizeof(Net));
        r.trained=r.orig;
        if(r.native)F.read(reinterpret_cast<char*>(r.trained.data()),r.trained.size()*sizeof(float));
        if(!F)throw std::runtime_error("checkpoint read failed");
        r.restore();
#ifdef SHD_TRACE
        trace_memory(r,ring,file);
        return;
#endif
        std::printf("%s,",file.c_str());
        r.evaluate(ring.data(201,Ntest));
        return;
    }
#else
    const std::string file = "out/" + std::to_string(n) + "_" + label;
    if (std::ifstream(file + ".csv").good()) return;
    double exponent = ring.exponent();
    if (!(exponent > 0)) throw std::runtime_error("nonpositive tangent growth");
#endif
    auto val = ring.data(101, Nval);
    Runner r(n, id, half_size);
    std::ofstream curve(file + ".curve");
    curve << "epoch,seconds,val_r2_1,val_r2_3,rmse1,rmse3\n";
    double best = 1.e30, total = 0;
    int selected = 0;
    for (int e = 0; e <= Epochs; e++) {
        double sec = e ? r.train(ring.data(e, Ntrain), e) : 0;
        total += sec;
        Quality a = r.evaluate(val);
        curve << e << "," << sec << "," << a.r2[0] << "," << a.r2[1] << "," << a.rmse[0] << ","
              << a.rmse[1] << std::endl;
        if (e && a.score() < best) {
            best = a.score();
            selected = e;
            r.capture();
        }
        if (e <= 1 || !(e % 4))
            std::printf("%s e%d sec=%.2f val %.4f %.4f\n", file.c_str(), e, sec, a.r2[0], a.r2[1]);
    }
    r.restore();
    double us;
    auto q = r.evaluate(ring.data(201, Ntest), &us);
    std::ofstream ckpt(file + ".bin", std::ios::binary);
    ckpt.write(reinterpret_cast<const char*>(&r.best), sizeof(Net));
    int count = sizeof(Core) / sizeof(float), off = shape::parameters;
    size_t changed, threshold = 0, leak = 0, edges = 0, adapt = 0, input = 0;
    if (r.native) {
        ckpt.write(reinterpret_cast<const char*>(r.trained.data()), r.trained.size() * sizeof(float));
        auto cmp = [&](int o, int l) { return changes(r.orig.data() + o, r.trained.data() + o, l); };
        changed = cmp(0, off);
        int t = parameters, l = t + full_shd::threshold_modules, d = l + full_shd::threshold_modules;
        int end = d + region_parameters + bands + quant_parameters;
        threshold = cmp(t, l - t);
        leak = cmp(l, d - l);
        edges = cmp(end, r.trained.size() - end);
        adapt = cmp(d, region_parameters);
        input = cmp(d + region_parameters, bands);
    } else
        changed = changes(reinterpret_cast<const float*>(&r.initial.c),
                          reinterpret_cast<const float*>(&r.best.c), count);
    auto head = changes(reinterpret_cast<const float*>(&r.initial.d),
                        reinterpret_cast<const float*>(&r.best.d), sizeof(Decoder) / sizeof(float));
    ckpt.close();
    if (!ckpt || !changed || !head) throw std::runtime_error("untrained core or head, or save failure");
    std::ofstream result(file + ".csv");
#ifdef SHD_MEMORY
    result<<"streams,model,task,epoch,r2,late_r2,rmse,late_rmse,us,streams_per_sec,train_sec,core_"
#else
    result << "streams,model,lyapunov,epoch,r2_1,r2_3,rmse1,rmse3,us,streams_per_sec,train_sec,core_"
#endif
              "changed,head_changed,thresholds,leaks,dynamics,gains,edges\n";
    result << std::setprecision(9) << n << "," << label << "," << exponent << "," << selected << ","
           << q.r2[0] << "," << q.r2[1] << "," << q.rmse[0] << "," << q.rmse[1] << "," << us << ","
           << n * 1e6 / us << "," << total << "," << changed << "," << head << "," << threshold << ","
           << leak << "," << adapt << "," << input << "," << edges << std::endl;
#ifdef SHD_MEMORY
    std::ofstream(file+".metrics")<<q.acc<<","<<q.f1<<","<<q.exact<<","<<chaos::load<<"\n";
#endif
    std::printf("TEST %s %.4f %.4f %.2fus core=%zu routes=%zu\n", file.c_str(), q.r2[0], q.r2[1], us,
                changed, edges);
}
#ifdef SHD_CELL_IO
#include "memory_joint.cuh"
#ifdef SHD_MAST
#include "mast_eval.cuh"
#ifdef SHD_MAST_STREAM
#include "mast_stream.cuh"
#endif
#endif
#ifdef SHD_SPIKE_IO
#include "memory_fast.cuh"
#ifdef SHD_ARCH_STREAM
#include "architecture_stream.cuh"
#ifdef SHD_CAPACITY
#include "capacity.cuh"
#endif
#endif
#endif
#endif
}  // namespace
int main(int argc, char** argv) {
#ifdef SHD_MAST_STREAM
    return mast_stream();
#endif
#ifdef SHD_MAST
    if(std::getenv("SMALL_MAST"))return mast_small();
#endif
#ifdef SHD_CAPACITY
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    for(int i=1;i<argc;i++)ChaosNative(false).capacity(std::stoi(argv[i]));
    return 0;
#endif
#ifdef SHD_ARCH_STREAM
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    for(int i=1;i<argc;i++)ChaosNative(false).stream_check(std::stoi(argv[i]));
    return 0;
#endif
#ifdef SHD_CELL_IO
#ifdef SHD_SPIKE_IO
#ifdef SHD_FLOW
    if(std::getenv("TRAIN_JOINT"))return joint_run(argc,argv);
#endif
    return fast_run(argc,argv);
#else
    return joint_run(argc,argv);
#endif
#endif
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        for (int i = 1; i < argc; i++) {
#ifdef SHD_MEMORY
            int v=std::stoi(argv[i]);chaos::task=v/100;chaos::load=v%100;
            if(chaos::task<1||chaos::task>3||(chaos::task==3?(chaos::load!=2&&chaos::load!=6):(chaos::load!=4&&chaos::load!=16)))return 2;
            measure(62,3);measure(62,0,true);measure(62,0);
#else
            int n = std::stoi(argv[i]);
            if (n < 1 || n > 1024) return 2;
            for (int id = 0; id < 5; id++) {
                measure(n, id);
            }
#ifdef SHD_HIDDEN_RING
            measure(n, 0, true);
            if (n == 998)
                for (int id = 0; id < 5; id++) measure(n, id, false, true);
#endif
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR %s\n", e.what());
        return 1;
    }
    return 0;
}





