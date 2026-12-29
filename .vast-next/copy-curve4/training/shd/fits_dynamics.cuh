#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define FITS_HD __host__ __device__
#else
#define FITS_HD
#endif

namespace fits {

inline constexpr float dt = 0.014f;
inline constexpr float mu = 25.0f;
inline constexpr float rho = 5.0f;
inline constexpr float decay_v = 1.0f - dt * mu;
inline constexpr float decay_a = 1.0f - dt * rho;
inline constexpr float two_pi = 6.2831853071795864769f;
inline constexpr float threshold = 1.0f;
inline constexpr int coordinates = 5;

struct Coefficients {
    float coupling, coupling_derivative;
    float beta1, beta2, lambda1, lambda2;
};

struct State {
    float v{}, a{}, w1{}, w2{};
};

struct Tape {
    float raw, y1, y2, old_a;
};

struct ParameterGrad {
    float frequency{}, beta1{}, beta2{}, lambda1{}, lambda2{}, bias{};
};

FITS_HD inline float guard_frequency() {
    const float limit = 0.95f * (1.0f + decay_v) * (1.0f + decay_a) / (dt * dt);
    return sqrtf(sqrtf(limit * (2.0f * rho * (rho + mu) + limit)) - rho * rho) / two_pi;
}

FITS_HD inline Coefficients coefficients(float frequency_raw, float beta1_raw, float beta2_raw,
                                         float lam1_raw, float lam2_raw) {
    const float omega_rho = two_pi / rho * expf(frequency_raw);
    const float omega2 = omega_rho * omega_rho;
    const float x = (1.0f + omega2) / (1.0f + mu / rho);
    const float root = sqrtf(1.0f + x * x);
    const float kappa = rho * (rho + mu) * x * x / (root + 1.0f);
    const float strength = sqrtf(kappa);
    const float derivative = rho * (rho + mu) * x / root * (2.0f * omega2 / (1.0f + mu / rho));
    return {dt * strength, 0.5f * dt * derivative / strength, tanhf(beta1_raw), tanhf(beta2_raw),
            1.0f / (1.0f + expf(-lam1_raw)), 1.0f / (1.0f + expf(-lam2_raw))};
}

FITS_HD inline float blend(float x, float y, float amount) {
    return (1.0f - amount) * x + amount * y;
}

// Matches the author's TDF-II M=2 kernel and reference.py at 8fe7e376.
FITS_HD inline float advance(const Coefficients& c, float input, State& state, Tape& tape) {
    const float raw = decay_v * state.v - c.coupling * state.a + input;
    const float y1 = state.w1 - c.beta1 * raw;
    const float y2 = state.w2 - c.beta2 * y1;
    const float mixed = blend(raw, blend(y1, y2, c.lambda2), c.lambda1);
    const float spike = float(mixed > threshold);
    tape = {raw, y1, y2, state.a};
    state = {mixed - threshold * spike, decay_a * state.a + c.coupling * raw,
             raw + c.beta1 * y1, y1 + c.beta2 * y2};
    return spike;
}

FITS_HD inline float backward(const Coefficients& c, const Tape& tape, float grad_spike,
                              State& carry, ParameterGrad& grad) {
    const float second = blend(tape.y1, tape.y2, c.lambda2);
    const float mixed = blend(tape.raw, second, c.lambda1);
    const float triangle = fmaxf(0.0f, 2.0f * (1.0f - 2.0f * fabsf(mixed - threshold)));
    const float g_mixed = carry.v + triangle * (grad_spike - threshold * carry.v);
    grad.lambda1 += g_mixed * (second - tape.raw) * c.lambda1 * (1.0f - c.lambda1);
    grad.lambda2 += g_mixed * c.lambda1 * (tape.y2 - tape.y1) * c.lambda2 * (1.0f - c.lambda2);

    const float g_y2 = g_mixed * c.lambda1 * c.lambda2 + carry.w2 * c.beta2;
    const float g_y1 = g_mixed * c.lambda1 * (1.0f - c.lambda2) + carry.w2
                       - g_y2 * c.beta2 + carry.w1 * c.beta1;
    const float g_raw = g_mixed * (1.0f - c.lambda1) + carry.w1 - g_y1 * c.beta1
                        + carry.a * c.coupling;
    grad.beta2 += (carry.w2 * tape.y2 - g_y2 * tape.y1) * (1.0f - c.beta2 * c.beta2);
    grad.beta1 += (carry.w1 * tape.y1 - g_y1 * tape.raw) * (1.0f - c.beta1 * c.beta1);
    grad.frequency += (carry.a * tape.raw - g_raw * tape.old_a) * c.coupling_derivative;
    grad.bias += g_raw;
    carry = {g_raw * decay_v, carry.a * decay_a - g_raw * c.coupling, g_y1, g_y2};
    return g_raw;
}

}  // namespace fits

#undef FITS_HD
