#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <random>
#include <vector>

struct Sample { double elapsed_us; uint64_t last_spikes, digest; };
struct Config { int sms, regs, local, shared, blocks; };
struct Shape { int blocks, warps; size_t neurons, words; };
struct Trial {
    const char* name;
    void* lib;
    Sample (*run)(const uint32_t*, uint32_t, uint32_t, int, int);
    int (*plan)(uint32_t*, size_t);
    int (*check)(const uint32_t*, unsigned, unsigned);
    Config (*config)();
    Shape (*shape)();
    std::vector<uint32_t> plan_data;
    std::vector<double> step_times;
};

int main(int argc, const char** argv) {
    if (argc < 8 || (argc - 4) % 2) return 1;
    const int samples = std::atoi(argv[1]);
    const auto seed = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
    const bool verify_local = std::atoi(argv[3]) != 0;
    if (samples < 1) return 1;

    std::vector<Trial> trials;
    for (int i = 4; i < argc; i += 2) {
        void* lib = dlopen(argv[i + 1], RTLD_LOCAL | RTLD_NOW);
        if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
        auto& trial = trials.emplace_back();
        trial.name = argv[i];
        trial.lib = lib;
        trial.run = reinterpret_cast<decltype(trial.run)>(dlsym(lib, "region_relay_run"));
        trial.plan = reinterpret_cast<decltype(trial.plan)>(dlsym(lib, "region_build_plan"));
        trial.check = reinterpret_cast<decltype(trial.check)>(dlsym(lib, "region_relay_check"));
        trial.config = reinterpret_cast<decltype(trial.config)>(dlsym(lib, "region_relay_config"));
        trial.shape = reinterpret_cast<decltype(trial.shape)>(dlsym(lib, "region_shape"));
        if (!(trial.run && trial.plan && trial.check && trial.config && trial.shape)) return 3;
        const Shape s = trial.shape();
        trial.plan_data.resize(s.words);
        if (s.neurons == 0 || trial.plan(trial.plan_data.data(), s.words)) return 3;
        if (trial.plan_data != trials.front().plan_data ||
            s.neurons != trials.front().shape().neurons ||
            s.warps != trials.front().shape().warps || s.blocks != trials.front().shape().blocks) {
            std::fprintf(stderr, "logical graph or ROI plan changed: %s\n", trial.name);
            return 3;
        }
        const Config c = trial.config();
        if (c.blocks < 1 || c.blocks * c.sms < s.blocks || trial.check(trial.plan_data.data(), 128, seed)) {
            std::fprintf(stderr, "not launchable or route check failed: %s\n", trial.name);
            return 4;
        }
        std::fprintf(stderr, "%s blocks=%d warps=%d regs=%d local=%d shared=%d sms=%d CTA/SM=%d\n",
                     trial.name, s.blocks, s.warps, c.regs, c.local, c.shared, c.sms, c.blocks);
    }
    if (verify_local) {
        // A deterministic control compares FP16 state with all regional currents at zero.
        // The ordinary routed benchmark below still executes asynchronous exchange.
        constexpr std::array seeds{1u, 17u, 65537u};
        constexpr std::array lengths{1u, 11u, 128u, 3000u, 30000u};
        constexpr size_t stride = 68;
        constexpr uint32_t multiplier_bits = (1u << 21) - 1;
        std::vector<Sample> expected;
        const auto shape = trials.front().shape();
        for (auto& trial : trials) {
            if (trial.shape().neurons != shape.neurons) return 5;
            auto plan = trial.plan_data;
            const auto s = trial.shape();
            const size_t compute_words = size_t(s.blocks) * s.warps * stride;
            const size_t plan_words_four_rows = compute_words + size_t(s.blocks) * 129;
            const size_t plan_words_five_rows = compute_words + size_t(s.blocks) * 161;
            if (s.words != plan_words_four_rows && s.words != plan_words_five_rows)
                return 5;
            for (size_t w = 0; w < compute_words; w += stride)
                for (size_t k = 4; k < stride; ++k)
                    plan[w + k] &= ~multiplier_bits;
            size_t sample = 0;
            for (auto local_seed : seeds)
                for (auto ticks : lengths) {
                    const auto v = trial.run(plan.data(), ticks, local_seed, -3, 1);
                    if (!std::isfinite(v.elapsed_us) || v.elapsed_us <= 0.0) return 5;
                    if (&trial == &trials.front()) expected.push_back(v);
                    else if (v.digest != expected[sample].digest || v.last_spikes != expected[sample].last_spikes) {
                        std::fprintf(stderr, "local state differs: %s seed=%u ticks=%u\n",trial.name,local_seed,ticks);
                        return 6;
                    }
                    ++sample;
                }
            std::fprintf(stderr, "%s local digest matches across %zu seed/tick cases\n", trial.name, sample);
        }
    }
    std::vector<size_t> order(trials.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::mt19937 shuffle(0x96ae21e7u);
    uint32_t ticks = 300000;
    if (const char* requested = std::getenv("SNN_BENCH_TICKS")) {
        char* end = nullptr;
        const unsigned long value = std::strtoul(requested, &end, 10);
        if (*requested == '\0' || *end != '\0' || value < 1 || value > UINT32_MAX) return 8;
        ticks = static_cast<uint32_t>(value);
    }
    for (int round = -3; round < samples; ++round) {
        std::shuffle(order.begin(), order.end(), shuffle);
        for (size_t which : order) {
            auto& t = trials[which];
            const auto v = t.run(t.plan_data.data(), ticks, seed, 1, 0);
            if (!std::isfinite(v.elapsed_us) || v.elapsed_us <= 0) return 7;
            if (round >= 0) t.step_times.push_back(v.elapsed_us / ticks);
        }
    }
    std::puts("variant,ticks,seed,samples,neurons,median_step_us,p10_step_us,p90_step_us,T_updates_s,lowest_T_updates_s,above_1_8_samples");
    for (auto& t : trials) {
        auto& series = t.step_times;
        std::sort(series.begin(), series.end());
        const double median = series[series.size() / 2];
        const auto neurons = t.shape().neurons;
        const auto above = std::count_if(series.begin(), series.end(), [neurons](double step) {
            return neurons * 1e-6 / step > 1.8;
        });
        std::printf("%s,%u,%u,%d,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%zu\n", t.name,ticks,seed,samples,neurons,
                    median,series[(series.size()-1)/10],series[(series.size()-1)*9/10],neurons*1e-6/median,
                    neurons*1e-6/series.back(),static_cast<size_t>(above));
    }
}
