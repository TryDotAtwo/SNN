#include <array>
#include <cstdint>
#include <cstdio>

namespace {
constexpr int tiles = 12;

struct Tile {
    uint32_t tensor;
    uint32_t auxiliary;
    bool operator==(const Tile& other) const {
        return tensor == other.tensor && auxiliary == other.auxiliary;
    }
};

uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

// Model only the data dependencies, using unique deterministic values to
// distinguish old Tensor, old CUDA and successor samples on different ticks.
Tile advance(Tile old, uint32_t next, uint32_t input, int tile) {
    return {mix(old.tensor + 3 * old.auxiliary + 7 * next + 13 * input + tile),
            mix(17 * old.tensor + 5 * old.auxiliary + 19 * next + 23 * input + tile)};
}

bool compare(int regions, int ticks, uint32_t seed) {
    const int span = tiles / regions;
    std::array<Tile, tiles> gold, blocked;
    for (int tile = 0; tile < tiles; ++tile) gold[tile] = {mix(seed + tile), mix(seed * 29 + tile)};
    blocked = gold;
    const auto sample = [&](const auto& state, int tick) {
        std::array<uint32_t, 3> input{};
        for (int roi = 0; roi < regions; ++roi)
            input[roi] = mix(seed + 47 * tick + 53 * roi + state[roi * span].auxiliary);
        return input;
    };
    const auto single_tick = [&](auto& state, const auto& input) {
        const auto old = state;
        for (int tile = 0; tile < tiles; ++tile) {
            const int roi = tile / span;
            const int next = roi * span + (tile + 1 - roi * span) % span;
            state[tile] = advance(old[tile], old[next].tensor, input[roi], tile);
        }
    };

    int tick = 0;
    for (; tick + 1 < ticks; tick += 2) {
        const auto gold_input = sample(gold, tick);
        const auto first_input = sample(blocked, tick);
        if (gold_input != first_input) return false;
        single_tick(gold, gold_input);
        std::array<uint32_t, 3> old_heads{};
        for (int roi = 0; roi < regions; ++roi) {
            const int head = roi * span;
            old_heads[roi] = blocked[head].tensor;
            blocked[head] = advance(blocked[head], blocked[head + 1].tensor, first_input[roi], head);
        }
        const auto second_input = sample(blocked, tick + 1);
        if (second_input != sample(gold, tick + 1)) return false;
        for (int roi = 0; roi < regions; ++roi) {
            const int head = roi * span;
            uint32_t next_old = old_heads[roi];
            uint32_t next_mid = blocked[head].tensor;
            for (int tile = head + span - 1; tile > head; --tile) {
                const auto old = blocked[tile];
                const auto mid = advance(old, next_old, first_input[roi], tile);
                if (!(mid == gold[tile])) return false;
                blocked[tile] = advance(mid, next_mid, second_input[roi], tile);
                next_old = old.tensor;
                next_mid = mid.tensor;
            }
            if (!(blocked[head] == gold[head])) return false;
            blocked[head] = advance(blocked[head], next_mid, second_input[roi], head);
        }
        single_tick(gold, second_input);
        if (blocked != gold) return false;
    }
    if (tick < ticks) {
        single_tick(blocked, sample(blocked, tick));
        single_tick(gold, sample(gold, tick));
    }
    return blocked == gold;
}
}  // namespace

int main() {
    int cases = 0;
    for (int regions : {1, 2, 3})
        for (int ticks : {0, 1, 2, 3, 10, 11, 64, 65, 128, 129, 3000, 30001})
            for (uint32_t seed = 0; seed < 100; ++seed) {
                if (!compare(regions, ticks, seed)) return 1;
                ++cases;
            }
    std::printf("PASS: %d schedules with changing sampled input, old CUDA state, and even/odd ticks\n",
                cases);
}
