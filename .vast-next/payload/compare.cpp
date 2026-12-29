#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

struct Sample { double elapsed_us; uint64_t last_spikes, digest; };
struct Config { int sms, regs, local, shared, blocks; };
struct Shape { int blocks, warps; size_t neurons, words; };
struct Trial {
    const char* name;
    const char* lib;
    Sample (*run)(const uint32_t*, uint32_t, uint32_t, int, int);
    int (*plan)(uint32_t*, size_t);
    int (*check)(const uint32_t*, unsigned, unsigned);
    Config (*config)();
    Shape (*shape)();
    std::vector<uint32_t> routing;
};

int main(int argc, const char** argv) {
    if (argc < 6 || (argc - 2) % 2 != 0) return 1;
    const int samples = std::atoi(argv[1]);
    if (samples < 1) return 1;
    std::vector<Trial> trials;
    for (int arg = 2; arg < argc; arg += 2)
        trials.push_back({argv[arg], argv[arg + 1]});
    uint64_t digest = 0;
    for (auto& t : trials) {
        auto* lib = dlopen(t.lib, RTLD_LOCAL | RTLD_NOW);
        if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
        t.run = reinterpret_cast<decltype(t.run)>(dlsym(lib, "region_relay_run"));
        t.plan = reinterpret_cast<decltype(t.plan)>(dlsym(lib, "region_build_plan"));
        t.config = reinterpret_cast<decltype(t.config)>(dlsym(lib, "region_relay_config"));
        t.check = reinterpret_cast<decltype(t.check)>(dlsym(lib, "region_relay_check"));
        t.shape = reinterpret_cast<decltype(t.shape)>(dlsym(lib, "region_shape"));
        assert(t.run && t.plan && t.config && t.check && t.shape);
        const auto shape = t.shape();
        assert(shape.neurons > 0);
        t.routing.resize(shape.words);
        assert(t.plan(t.routing.data(), t.routing.size()) == 0);
        const auto c = t.config();
        const auto s = t.run(t.routing.data(), 30000, 1, 1, 1);
        std::fprintf(stderr, "%s regs=%d local=%d shared=%d CTA/SM=%d digest=%016llx\n",
            t.name, c.regs, c.local, c.shared, c.blocks, (unsigned long long)s.digest);
        digest = s.digest;
        if (&t != &trials[0] && t.check(t.routing.data(), 128, 1) != 0) return 4;
    }
    constexpr std::array periods{1};
    using Measure = std::array<std::vector<double>, periods.size()>;
    std::vector<Measure> times(trials.size());
    for (int round = -2; round < samples; ++round)
        for (size_t p = 0; p < periods.size(); ++p)
            for (size_t i = 0; i < trials.size(); ++i) {
                const size_t k = (i + (round + 2) + p) % trials.size();
                auto& trial = trials[k];
                const auto s = trial.run(trial.routing.data(), 30'000, 1, periods[p], 0);
                if (s.elapsed_us <= 0) return 5;
                if (round >= 0) times[k][p].push_back(s.elapsed_us / 30'000);
            }
    std::puts("variant,poll,ticks,seed,samples,median_step_us,T_updates_s");
    for (size_t i = 0; i < trials.size(); ++i)
        for (size_t p = 0; p < periods.size(); ++p) {
            auto& values = times[i][p];
            std::sort(values.begin(), values.end());
            const double mid = values[values.size() / 2];
            std::printf("%s,%d,30000,1,%d,%.6f,%.6f\n", trials[i].name, periods[p], samples, mid, trials[i].shape().neurons * 1e-6 / mid);
        }
}
