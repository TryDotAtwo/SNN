#pragma once

// Training only. All 32 lanes call delta together. The first 18 hold one
// parent's policy logits. The value output and padding have no contribution.
namespace cube_rank {
constexpr unsigned mask = 0xffffffffu;
constexpr int moves = 18;
constexpr int width = 8;
constexpr float temperature = 0.25f;
constexpr float margin = 0.25f;
inline float configured_weight() {
    const char* value = std::getenv("CUBE_RANK_WEIGHT");
    if (!value) return 0.f;
    char* end = nullptr;
    const float weight = std::strtof(value, &end);
    if (value == end || *end || !std::isfinite(weight) || weight < 0.f)
        throw std::invalid_argument("CUBE_RANK_WEIGHT expects a finite nonnegative number");
    return weight;
}

__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(mask, x, d);
    return x;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + __expf(-x / temperature));
}

// Gradient of weight * T * softplus((cut + margin - witness) / T).
// A lower-length continuation seen in the walks is a witness. Use logsumexp
// over witnesses so any one can keep the path alive. Unlabelled moves only
// define a relative cutoff. No absolute distance or BFS information enters.
__device__ __forceinline__ float delta(float logit, float target, float weight) {
    if (weight == 0.f) return 0.f; // warp-uniform
    const int lane = threadIdx.x & 31;
    const bool known = lane < moves && target > 0.f;
    const bool rival = lane < moves && !known;
    const unsigned rivals = __ballot_sync(mask, rival);
    const int count = __popc(rivals);
    if (count < width || count == moves) return 0.f;

    constexpr float low = -3.402823466e+38f;
    float peak = known ? logit : low;
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d));
    const float p = known ? __expf((logit - peak) / temperature) : 0.f;
    const float mass = sum(p);
    const float witness = peak + temperature * __logf(mass);

    // Solve sum_j sigmoid((logit_j - cut) / T) = 7.5 over rivals.
    // Start at the eighth highest rival, using lane order only to break
    // exact ties in the initial bracket. For 8..17 rivals, +/- 4T brackets
    // the smooth root regardless of the score spread.
    const float score = rival ? logit : low;
    int ahead = 0;
    #pragma unroll
    for (int j = 0; j < moves; ++j) {
        const float other = __shfl_sync(mask, score, j);
        ahead += other > score || (other == score && j < lane);
    }
    const unsigned pivot = __ballot_sync(mask, rival && ahead == width - 1);
    float cut = __shfl_sync(mask, score, __ffs(pivot) - 1);
    float step = 2.f * temperature;
    #pragma unroll 1
    for (int it = 0; it < 14; ++it) {
        const float above = sum(sigmoid(score - cut));
        cut += above > width - 0.5f ? step : -step;
        step *= 0.5f;
    }
    // Implicit differentiation of the smooth cutoff. The positive and
    // negative gradient masses cancel, each bounded by the loss weight.
    const float s = sigmoid(score - cut);
    const float h = s * (1.f - s);
    const float denom = fmaxf(sum(h), 1.e-8f);
    const float scale = weight * sigmoid(cut + margin - witness);
    return scale * (h / denom - p / mass);
}

// Same per-board objective in double for the Transformer's directional
// derivative check. Solve independently from the extrema of all rival logits.
inline double loss(const float* logits, const float* target, float weight) {
    if (weight == 0.f) return 0.;
    double peak = -3.402823466e+38, hi = peak, lo = -peak;
    int count = 0;
    for (int a = 0; a < moves; ++a) {
        if (target[a] > 0.f) {
            peak = std::fmax(peak, double(logits[a]));
        } else {
            ++count;
            hi = std::fmax(hi, double(logits[a]));
            lo = std::fmin(lo, double(logits[a]));
        }
    }
    if (count < width || count == moves) return 0.;
    double mass = 0.;
    for (int a = 0; a < moves; ++a)
        if (target[a] > 0.f) mass += std::exp((logits[a] - peak) / temperature);
    const double witness = peak + temperature * std::log(mass);
    lo -= 4. * temperature;
    hi += 4. * temperature;
    for (int it = 0; it < 52; ++it) {
        const double cut = 0.5 * (lo + hi);
        double above = 0.;
        for (int a = 0; a < moves; ++a)
            if (target[a] <= 0.f) above += 1. / (1. + std::exp((cut - logits[a]) / temperature));
        if (above > width - 0.5) lo = cut;
        else hi = cut;
    }
    const double gap = 0.5 * (lo + hi) + margin - witness;
    return weight * (std::fmax(0., gap)
                     + temperature * std::log1p(std::exp(-std::fabs(gap) / temperature)));
}
} // namespace cube_rank
