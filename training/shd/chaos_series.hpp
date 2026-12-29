#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <stdexcept>

namespace chaos {
constexpr int D = 16, H = 32, K = 2, T = 2 * D;
constexpr int Ntrain = 256, Nval = 64, Ntest = 256, Batch = 8, Epochs = 16;
constexpr double coupling = .10;
struct Ring {
    int n;
    std::vector<double> x, y, v, w;
    explicit Ring(int n) : n(n), x(n), y(n), v(n), w(n) {}
    void init(std::mt19937_64& g) {
        for (double& z : x) z = std::generate_canonical<double, 53>(g);
    }
    double mix(const std::vector<double>& a, int i) const {
        return (1 - coupling) * a[i] + (.5 * coupling) * (a[(i + n - 1) % n] + a[(i + 1) % n]);
    }
    double advance(bool tangent = false) {
        for (int i = 0; i < n; i++) {
            y[i] = 4 * x[i] * (1 - x[i]);
            if (tangent) w[i] = (4 - 8 * x[i]) * v[i];
        }
        double norm = 0;
        for (int i = 0; i < n; i++) {
            x[i] = mix(y, i);
            if (tangent) {
                v[i] = mix(w, i);
                norm += v[i] * v[i];
            }
        }
        if (!tangent) return 0;
        norm = std::sqrt(norm);
        for (auto& d : v) d /= norm;
        return std::log(norm);
    }
    double exponent() {
        std::mt19937_64 g(17);
        init(g);
        for (auto& d : v) d = 1 / std::sqrt(double(n));
        double sum = 0;
        for (int t = -512; t < 4096; t++) {
            double r = advance(true);
            if (t >= 0) sum += r;
        }
        return sum / 4096;
    }
    // Fresh independent initial conditions per example, epoch and split.
    std::vector<float> data(int split, int count) {
        std::mt19937_64 g(1 + 1000003ull * split);
        std::vector<float> a(size_t(n) * count * (D + K));
        for (int i = 0; i < count; i++) {
            init(g);
            for (int k = 0; k < 64; k++) advance();
            auto base = a.data() + size_t(i) * n * (D + K);
            for (int t = 0; t < D + 3; t++) {
                if (t != D + 1)
                    for (int j = 0; j < n; j++) base[j * (D + K) + (t <= D ? t : D + 1)] = float(x[j]);
                advance();
            }
        }
        return a;
    }
};
}  // namespace chaos
