// Frozen-state capacity probe. One common input panel, one call for all streams.
#include "full_forward.cuh"
#include "full_inference.cuh"
#include "fits_dynamics.cuh"
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
using namespace std;
namespace sf = full_shd;
constexpr int R = 998, T = 100, D = 16, Tick = sf::inference_bin_ticks, B = T / Tick, F = B > D ? B : D,
              Train = 512, Test = 256, Samples = Train + Test;
static_assert(shd::full::regions_count == R);
void ck(cudaError_t s) {
    if (s) {
        fprintf(stderr, "%s\n", cudaGetErrorString(s));
        exit(1);
    }
}
template <class U>
U* alloc(size_t n) {
    U* p;
    ck(cudaMalloc(&p, n * sizeof(U)));
    return p;
}
template <class U>
U* put(const vector<U>& v) {
    U* p = alloc<U>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(U), cudaMemcpyHostToDevice));
    return p;
}
struct Row {
    float x[F];
};
struct Head {
    float a[2][F + 1];
};
struct Matrix {
    float a[D][D];
};
__constant__ Matrix w[10];
__constant__ float inp[3][D];
__constant__ fits::Coefficients fp[D];
__device__ float sig(float x) { return 1 / (1 + expf(-x)); }
// Each stream emits one pulse per bin. The bit of the
// innovation changes its amplitude. Use the other half-bin for overflow IDs.
#ifdef RING
using Words = unsigned long long;
constexpr int Steps = 50;
__device__ float drive(const Words* p, int s, int t) {
    return t % 2 == int(s >= R) ? ((p[s] >> (t / 2)) & 1 ? .375f : .0625f) : 0;
}
#else
using Words = unsigned short;
constexpr int Steps = B;
__device__ float drive(const Words* p, int s, int t) {
    int phase = t % 10 - (s >= R ? 5 : 0);
    return phase >= 0 && phase < 3 ? ((p[s] >> (t / 10)) & 1 ? .375f : .0625f) : 0;
}
#endif
__global__ void encode(const Words* p, int n, half* e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * T) return;
    int s = i % R, t = i / R;
    e[i] = __float2half((s < n ? drive(p, s, t) : 0) + (s + R < n ? drive(p, s + R, t) : 0));
}
__global__ void counts(const unsigned* c, int n, Row* f) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    Row r = {};
    for (int b = 0; b < B; b++) r.x[b] = c[b * R + s % R];
    f[s] = r;
}
__device__ float mat(int k, int lane, float x) {
    float a = 0;
#pragma unroll
    for (int i = 0; i < D; i++) a = fmaf(w[k].a[lane][i], __shfl_sync(0xffffffff, x, i, D), a);
    return a;
}
template <int M>
__global__ void model(const Words* p, int n, Row* f) {
    int lane = threadIdx.x % D, s = (blockIdx.x * blockDim.x + threadIdx.x) / D;
    if (s >= n && s / 2 >= (n + 1) / 2) return;
    int j = min(s, n - 1);
    float h = 0;
    fits::State st{};
    fits::Tape tape{};
    Row r = {};
    if constexpr (M == 4) {
        // Single pre-normalised causal Transformer block. Only the last query is needed.
        float q = 0, num = 0, den = 0;
        for (int a = Steps - 1; a >= 0; a--) {
            float x =
                (((p[j] >> a) & 1) ? 1.f : -1.f) * inp[0][lane] + sinf((lane + 1) * (a + 1) * .37f);
            float mean = x;
            for (int k = 8; k; k /= 2) mean += __shfl_xor_sync(~0u, mean, k, D);
            float z = x - mean / D;
            float v = z * z;
            for (int k = 8; k; k /= 2) v += __shfl_xor_sync(~0u, v, k, D);
            z *= rsqrtf(v / D + 1e-5f);
            if (a == Steps - 1) {
                q = mat(0, lane, z);
                h = x;
            }
            float score = q * mat(1, lane, z);
            for (int k = 8; k; k /= 2) score += __shfl_xor_sync(~0u, score, k, D);
            float b = expf(score * .25f);
            num += b * mat(2, lane, z);
            den += b;
        }
        h += mat(3, lane, num / den);
        h += mat(5, lane, fmaxf(0, mat(4, lane, h)));
    } else if constexpr (M == 3) {
        for (int a = 0; a < Steps; a++) {
            float x = ((p[j] >> a) & 1) ? 1.f : -1.f;
            float z = sig(inp[0][lane] * x + mat(0, lane, h) + .2f * lane - 1.f);
            float g = sig(inp[1][lane] * x + mat(1, lane, h));
            h = z * h + (1 - z) * tanhf(inp[2][lane] * x + mat(2, lane, g * h));
        }
    } else {
        float sum = 0;
        for (int t = 0; t < T; t++) {
            float x = drive(p, j, t) * (.65f + .22f * lane);
            float out;
            if constexpr (M == 1)
                out = fits::advance(fp[lane], x, st, tape);
            else {
                h = h * (.72f + .018f * lane) + x;
                out = h >= 1;
                h -= out;
            }
            sum += out;
            if (t % Tick == Tick - 1) {
                for (int k = 8; k; k /= 2) sum += __shfl_xor_sync(~0u, sum, k, D);
                r.x[t / Tick] = sum;
                sum = 0;
            }
        }
    }
    if (s < n) {
        if constexpr (M >= 3)
            f[s].x[lane] = h;
        else if (!lane)
            f[s] = r;
    }
}
// Shared definition of the ring coupling for all five heads.
__global__ void decode(const Row* f, int n, const Head* head, unsigned char* y, int start, int stop,
                       int own) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    int value = 0;
    for (int k = 0; k < 2; k++) {
        float v = head[s].a[k][F];
        int src = k && !own ? (s + n - 1) % n : s;
        for (int j = start; j < stop; j++) v = fmaf(f[src].x[j], head[s].a[k][j], v);
        value |= (v > 0) << k;
    }
    y[s] = value;
}
int label(const Words* p, int n, int s, int k) {
    int pos = Steps == 50 ? (k ? 35 : 15) : (k ? 6 : 2);
    return (p[k ? (s + n - 1) % n : s] >> pos) & 1;
}
// Independent ridge probes with train-only centering and feature scaling.
Head fit(const Row* rows, const Words* p, int n, int s, int lo, int hi) {
    Head h = {};
    int m = hi - lo;
    for (int k = 0; k < 2; k++) {
        double a[F][F + 1] = {}, mu[F] = {}, scale[F] = {}, my = 0;
        int src = k ? (s + n - 1) % n : s;
        for (int i = 0; i < Train; i++) {
            auto x = rows[i * n + src].x + lo;
            double y = 2 * label(p + i * n, n, s, k) - 1;
            my += y;
            for (int j = 0; j < m; j++) {
                mu[j] += x[j];
                a[j][m] += y * x[j];
                for (int l = 0; l <= j; l++) a[j][l] += double(x[j]) * x[l];
            }
        }
        my /= Train;
        for (int j = 0; j < m; j++) mu[j] /= Train;
        for (int j = 0; j < m; j++) {
            scale[j] = sqrt(max(1.e-12, a[j][j] / Train - mu[j] * mu[j]));
            a[j][m] = (a[j][m] / Train - my * mu[j]) / scale[j];
            for (int l = 0; l <= j; l++)
                a[l][j] = a[j][l] = (a[j][l] / Train - mu[j] * mu[l]) / (scale[j] * scale[l]);
            a[j][j] += .001;
        }
        for (int j = 0; j < m; j++) {
            double v = a[j][j];
            for (int l = j; l <= m; l++) a[j][l] /= v;
            for (int i = 0; i < m; i++)
                if (i != j) {
                    double c = a[i][j];
                    for (int l = j; l <= m; l++) a[i][l] -= c * a[j][l];
                }
        }
        for (int j = 0; j < m; j++) {
            double v = a[j][m] / scale[j];
            h.a[k][lo + j] = v;
            my -= mu[j] * v;
        }
        h.a[k][F] = my;
    }
    return h;
}
int main() {
    vector<float> weight(shd::full::parameters);
    sf::native_initial_weights(weight.data(), 1);
    vector<unsigned> plan(sf::native_plan_words());
    if (sf::native_plan(plan.data(), plan.size())) return 2;
    auto W = put(weight);
    auto P = put(plan);
    auto boxes = alloc<unsigned>(sf::native_mailbox_words());
    auto e = alloc<half>(T * R);
    auto c = alloc<unsigned>(B * R);
    ck(sf::configure_native_inference());
    mt19937 rng(1);
    normal_distribution<float> norm;
    Matrix mx[10];
    float in[3][D];
    fits::Coefficients coeff[D];
    for (auto& m : mx)
        for (auto& row : m.a)
            for (auto& v : row) v = norm(rng) / 4;
    for (auto& row : in)
        for (auto& v : row) v = norm(rng);
    for (int i = 0; i < D; i++)
        coeff[i] = fits::coefficients(-.5f + i * .17f, .45f * norm(rng), .45f * norm(rng), 0, 0);
    ck(cudaMemcpyToSymbol(w, mx, sizeof(mx)));
    ck(cudaMemcpyToSymbol(inp, in, sizeof(in)));
    ck(cudaMemcpyToSymbol(fp, coeff, sizeof(coeff)));
    cudaEvent_t begin, end;
    ck(cudaEventCreate(&begin));
    ck(cudaEventCreate(&end));
    puts("streams,model,readout,accuracy,own_bit,neighbor_bit,us_panel,streams_per_s");
    for (int n : {1, 4, 16, 64, 256, 998, 1024}) {
        vector<Words> bits(Samples * n);
        for (int i = 0; i < Samples; i++) {
            mt19937 g(1 + i);
            Words* x = bits.data() + i * n;
#ifdef RING
            for (int j = 0; j < n; j++) {
                Words a = g(), b = g();
                x[j] = a | ((b & 7) << 32);
            }
            // At t a two-bit symbol is emitted. Its parity drives later inputs.
            for (int t = 35; t < Steps; t++)
                for (int j = 0; j < n; j++) {
                    Words pair = (x[j] >> (t - 35)) ^ (x[(j + n - 1) % n] >> (t - 15));
                    x[j] |= (pair & 1) << t;
                }
#else
            for (int j = 0; j < n; j++) x[j] = g() & 1023;
#endif
        }
        auto input = put(bits);
        auto f = alloc<Row>(Samples * n);
        auto y = alloc<unsigned char>(Test * n);
        auto h = alloc<Head>(n);
        vector<Row> rows(Samples * n);
        vector<Head> heads(n);
        vector<unsigned char> pred(Test * n);
        int b = (n + 127) / 128, grid = (n * D + 127) / 128;
        const char* names[] = {"SNN", "FiTS", "LIF", "GRU", "Transformer"};
        for (int m = 0; m < (Tick == 2 ? 3 : 5); m++) {
            auto run = [&](int i) {
                auto p = input + i * n;
                auto dst = f + i * n;
                switch (m) {
                    case 0:
                        encode<<<(R * T + 255) / 256, 256>>>(p, n, e);
                        ck(sf::native_inference(W, P, boxes, T, e, c));
                        counts<<<b, 128>>>(c, n, dst);
                        break;
                    case 1:
                        model<1><<<grid, 128>>>(p, n, dst);
                        break;
                    case 2:
                        model<2><<<grid, 128>>>(p, n, dst);
                        break;
                    case 3:
                        model<3><<<grid, 128>>>(p, n, dst);
                        break;
                    case 4:
                        model<4><<<grid, 128>>>(p, n, dst);
                        break;
                }
            };
            for (int i = 0; i < Train; i++) run(i);
            ck(cudaMemcpy(rows.data(), f, Train * n * sizeof(Row), cudaMemcpyDeviceToHost));
            for (int mode = 0; mode < (m < 3 ? 3 : 2); mode++) {
                int hi = m < 3 ? B : D, lo = mode == 2 ? B - 1 : 0;
                if (mode != 1) {
                    for (int s = 0; s < n; s++) heads[s] = fit(rows.data(), bits.data(), n, s, lo, hi);
                    ck(cudaMemcpy(h, heads.data(), n * sizeof(Head), cudaMemcpyHostToDevice));
                }
                if (!mode) ck(cudaEventRecord(begin));
                for (int i = 0; i < Test; i++) {
                    if (!mode) run(i + Train);
                    decode<<<b, 128>>>(f + (i + Train) * n, n, h, y + i * n, lo, hi, mode == 1);
                }
                float ms = 0;
                if (!mode) {
                    ck(cudaEventRecord(end));
                    ck(cudaEventSynchronize(end));
                    ck(cudaEventElapsedTime(&ms, begin, end));
                }
                ck(cudaMemcpy(pred.data(), y, Test * n, cudaMemcpyDeviceToHost));
                int good = 0, a = 0, z = 0;
                for (int i = 0; i < Test; i++)
                    for (int s = 0; s < n; s++) {
                        auto p = &bits[(i + Train) * n];
                        int diff = pred[i * n + s] ^ (label(p, n, s, 0) + 2 * label(p, n, s, 1));
                        good += !diff;
                        a += !(diff & 1);
                        z += !(diff & 2);
                    }
                double q = 1. / (Test * n);
                printf("%d,%s,%s,%.6f,%.6f,%.6f,", n, names[m],
                       mode == 0   ? "full"
                       : mode == 1 ? "self_only"
                                   : "last_bin",
                       good * q, a * q, z * q);
                if (!mode)
                    printf("%.3f,%.1f\n", ms * 1000 / Test, Test * n * 1000. / ms);
                else
                    puts(",");
                fflush(stdout);
            }
        }
        cudaFree(input);
        cudaFree(f);
        cudaFree(y);
        cudaFree(h);
    }
}
