#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
namespace chaos {
constexpr int D = 16, H = 32, K = 2, T = 2 * D;
constexpr int Ntrain = 256, Nval = 64, Ntest = 256, Batch = 8, Epochs = 16;
// Lift the scalar delayed process into a shift register, including its tangent.
struct Ring {
    static constexpr int slots = 12;
    int n, head = 0;
    std::vector<double> x, v, y, w, peak, feedback;
    std::vector<int> delay;
    bool last = false;
    explicit Ring(int size)
        : n(size), x(n * slots), v(n * slots), y(n), w(n), peak(n), feedback(n), delay(n) {}
    int index(int j, int lag = 0) const { return ((head + slots - lag) % slots) * n + j; }
    void init(std::mt19937_64& g) {
        auto u = [&]() { return std::generate_canonical<double, 53>(g); };
        head = 0;
        for (int j = 0; j < n; j++) {
            peak[j] = .34 + .32 * u();
            feedback[j] = .22 + .16 * u();
            delay[j] = 3 + int(8 * u());
            for (int r = 0; r < slots; r++) x[index(j, r)] = u();
        }
    }
    static double tent(double z, double p) { return z < p ? z / p : (1 - z) / (1 - p); }
    static double slope(double z, double p) { return z < p ? 1 / p : -1 / (1 - p); }
    double mix(const std::vector<double>& a, int j) const {
        return .90 * a[j] + .05 * (a[(j + n - 1) % n] + a[(j + 1) % n]);
    }
    double advance(bool tangent = false) {
        for (int j = 0; j < n; j++) {
            int a = index(j), b = index(j, delay[j]);
            double p = peak[j], c = feedback[j];
            y[j] = (1 - c) * tent(x[a], p) + c * tent(x[b], p);
            if (tangent) w[j] = (1 - c) * slope(x[a], p) * v[a] + c * slope(x[b], p) * v[b];
        }
        head = (head + 1) % slots;
        for (int j = 0; j < n; j++) {
            x[index(j)] = mix(y, j);
            if (tangent) v[index(j)] = mix(w, j);
        }
        if (!tangent) return 0;
        double size = 0;
        for (auto z : v) size += z * z;
        size = std::sqrt(size);
        for (auto& z : v) z /= size;
        return std::log(size);
    }
    double exponent() {
        // Diagnostic only, independent of the train, validation and test trajectories.
        std::mt19937_64 g(17);
        init(g);
        for (auto& d : v) d = 1 / std::sqrt(double(v.size()));
        double sum = 0;
        for (int t = -512; t < 4096; t++) {
            double r = advance(true);
            if (t >= 0) sum += r;
        }
        return sum / 4096;
    }
    std::vector<float> data(int split, int count) {
        std::mt19937_64 g(1 + 1000003ull * split);
        std::vector<float> a(size_t(n) * count * (D + K));
        for (int i = 0; i < count; i++) {
            init(g);
            for (int t = 0; t < 64; t++) advance();
            auto* base = a.data() + size_t(i) * n * (D + K);
            for (int t = 0; t < D + 3; t++) {
                if (t != D + 1)
                    for (int j = 0; j < n; j++)
                        base[j * (D + K) + (t <= D ? t : D + 1)] =
                            last && t < D - 1 ? .5f : float(x[index(j)]);
                advance();
            }
        }
        return a;
    }
};
}  // namespace chaos
