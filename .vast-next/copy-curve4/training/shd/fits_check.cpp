#include "fits_dynamics.cuh"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {

constexpr int ticks = 100;
using Sequence = std::array<float, ticks>;
using Parameters = std::array<float, fits::coordinates>;
using State = fits::State;

float dot(State x, State y) {
    return x.v * y.v + x.a * y.a + x.w1 * y.w1 + x.w2 * y.w2;
}

void near(float actual, float expected, float tolerance) {
    if (std::abs(actual - expected) > tolerance * (1.0f + std::abs(expected))) {
        std::cerr << "actual " << actual << ", expected " << expected << '\n';
        throw std::runtime_error("FiTS numerical check failed");
    }
}

fits::Coefficients coefficients(const Parameters& p) {
    return fits::coefficients(p[0], p[1], p[2], p[3], p[4]);
}

// Alternative direct-form recurrence for both all-pass stages. It checks the
// implementation's carried TDF-II states through the mixed output and spikes.
void check_forward(const Parameters& p, const Sequence& input) {
    const auto c = coefficients(p);
    float v = 0, adaptation = 0, raw_prev = 0, y1_prev = 0, y2_prev = 0;
    State tdf{};
    int total_spikes = 0;
    for (const float current : input) {
        const float raw = fits::decay_v * v - c.coupling * adaptation + current;
        adaptation = fits::decay_a * adaptation + c.coupling * raw;
        const float y1 = raw_prev + c.beta1 * (y1_prev - raw);
        const float y2 = y1_prev + c.beta2 * (y2_prev - y1);
        const float mix = (1 - c.lambda1) * raw + c.lambda1 * ((1 - c.lambda2) * y1 + c.lambda2 * y2);
        const bool spiked = mix > 1;
        v = mix - float(spiked);
        fits::Tape tape;
        near(fits::advance(c, current, tdf, tape), float(spiked), 0);
        near(tdf.v, v, 2e-6f);
        near(tdf.a, adaptation, 2e-6f);
        near(tape.y1, y1, 2e-6f);
        near(tape.y2, y2, 2e-6f);
        raw_prev = raw;
        y1_prev = y1;
        y2_prev = y2;
        total_spikes += spiked;
    }
    if (!total_spikes || total_spikes >= ticks) throw std::runtime_error("test needs spikes and silent ticks");
}

void check_backward(const Parameters& params, const Sequence& input, const Sequence& spike_gradient) {
    const State terminal{0.12f, -0.07f, 0.02f, 0.04f};
    const auto c = coefficients(params);
    State base{};
    Sequence spike{}, pre_reset{}, triangle{}, input_gradient{};
    std::array<fits::Tape, ticks> tape{};
    for (int t = 0; t < ticks; ++t) {
        spike[t] = fits::advance(c, input[t], base, tape[t]);
        pre_reset[t] = base.v + spike[t];
        triangle[t] = std::max(0.0f, 2 * (1 - 2 * std::abs(pre_reset[t] - 1)));
    }

    // At the original trajectory this local linear surrogate gives exactly
    // the same value as each hard spike and the intended backward derivative.
    const auto loss = [&](const Parameters& p, const Sequence& stimulus) {
        const auto cc = coefficients(p);
        State s{};
        double result = 0;
        for (int t = 0; t < ticks; ++t) {
            fits::Tape tmp;
            const float hard = fits::advance(cc, stimulus[t], s, tmp);
            const float analog = s.v + hard;
            const float soft = spike[t] + triangle[t] * (analog - pre_reset[t]);
            s.v = analog - soft;
            result += spike_gradient[t] * soft;
        }
        return result + dot(s, terminal);
    };

    State adjoint = terminal;
    fits::ParameterGrad grad{};
    for (int t = ticks - 1; t >= 0; --t) {
        input_gradient[t] = fits::backward(c, tape[t], spike_gradient[t], adjoint, grad);
    }
    const Parameters analytic{grad.frequency, grad.beta1, grad.beta2, grad.lambda1, grad.lambda2};
    constexpr float epsilon = 0.002f;
    for (std::size_t p = 0; p < params.size(); ++p) {
        auto plus = params;
        auto minus = params;
        plus[p] += epsilon;
        minus[p] -= epsilon;
        near(analytic[p], float((loss(plus, input) - loss(minus, input)) / (2 * epsilon)), 0.005f);
    }
    for (const int t : {0, 10, 52, 99}) {
        auto plus = input;
        auto minus = input;
        plus[t] += epsilon;
        minus[t] -= epsilon;
        near(input_gradient[t], float((loss(params, plus) - loss(params, minus)) / (2 * epsilon)), 0.005f);
    }
}

}  // namespace

int main() try {
    Sequence input{}, spike_gradient{};
    for (int t = 0; t < ticks; ++t) {
        input[t] = 0.71f + 0.21f * std::sin(float(t) * 0.81f) + 0.43f * std::cos(float(t) * 0.39f)
            + (t % 17 == 0 ? 1.7f : 0.0f);
        spike_gradient[t] = 0.02f * std::sin(float(t) * 0.27f);
    }
    for (const Parameters p : {Parameters{std::log(4.0f), 0.2f, -0.4f, -0.8f, 0.3f},
                              Parameters{std::log(8.0f), -0.1f, 0.3f, -0.2f, -0.8f}}) {
        check_forward(p, input);
        check_backward(p, input, spike_gradient);
    }
    std::cout << "FiTS M=2: 100-tick reference parity and finite-difference BPTT passed; 14 ms guard "
              << fits::guard_frequency() << " Hz\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
