#define main audited_route_probe
#include "probe.cpp"
#undef main

int main() {
    std::vector<uint32_t> plan(plan_words);
    if (const int err = region_build_plan(plan.data(), plan.size())) return err;
    const auto count_routes = [&](size_t offset) {
        unsigned local = 0, remote = 0;
        for (int w = 0; w < warps; ++w)
            for (unsigned k = 4; k < plan_stride; ++k) {
                const auto route = plan[offset + size_t(w) * plan_stride + k];
                if (route & route_multiplier_mask) (route & remote_flag ? remote : local)++;
            }
        return std::pair{local, remote};
    };
    const auto erase_routes = [&](size_t offset) {
        for (int w = 0; w < warps; ++w)
            for (unsigned k = 4; k < plan_stride; ++k)
                plan[offset + size_t(w) * plan_stride + k] &= ~route_multiplier_mask;
    };
    unsigned n = 0;
    for (auto offset : {size_t(0), relay_compute_plan_offset}) {
        erase_routes(offset);
        const auto [local, remote] = count_routes(relay_compute_plan_offset);
        std::printf("after %u table(s) masked: relay plan local=%u remote=%u (plan offset=%zu, total words=%zu)\n",
                    ++n,local,remote,relay_compute_plan_offset,plan_words);
        if (n == 1 && local == 0) return 7;
        if (n == 2 && (local || remote)) return 8;
    }
    return 0;
}
