#include "region_snn_device.cuh"

namespace region_snn {
struct Shape {
    int blocks;
    int warps_per_block;
    size_t neurons;
    size_t plan_words;
};
struct SweepStats {
    uint32_t minimum;
    uint32_t median;
    uint32_t maximum;
};
} // namespace region_snn

extern "C" const void* region_relay_kernel(bool trace);
extern "C" std::size_t region_relay_shared_bytes();

namespace {
using namespace region_snn;
using namespace warp_bench;

template<class T>
struct DeviceBuffer {
    T* data{};
    explicit DeviceBuffer(size_t count) { CUDA(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr size_t plan_words = compute_plan_words + size_t(relay_plan_stride) * blocks;
constexpr int roi_count = region_graph::roi_count;
constexpr size_t total_cells = size_t(warps) * cells;

struct Dispatch {
    const void* fn;
    int physical_warps;
    size_t shared;
};

Dispatch dispatch(bool relay_mode, bool trace) {
    if (relay_mode) return {region_relay_kernel(trace), block_warps + 1, region_relay_shared_bytes()};
    const auto* fn = trace ? reinterpret_cast<const void*>(kernel<true>)
                           : reinterpret_cast<const void*>(kernel<false>);
    return {fn, block_warps, shared_bytes};
}

bool launchable(Dispatch mode) {
    const auto capacity = config(mode.fn, mode.physical_warps, mode.shared);
    return capacity.blocks_per_sm * capacity.sms >= blocks && runner().device.cooperativeLaunch;
}

void launch(Dispatch mode, const float* weight, const uint32_t* plan, uint32_t* global,
            float* voltage, uint32_t* spikes, unsigned ticks, int poll, uint32_t* counts,
            uint32_t* sweeps = nullptr) {
    void* args[] = {&weight, &plan, &global, &voltage, &spikes, &ticks, &poll, &counts, &sweeps};
    CUDA(cudaLaunchCooperativeKernel(mode.fn, blocks, 32 * mode.physical_warps, args, mode.shared, nullptr));
}

std::vector<float> generate_weights(int count, uint32_t seed) {
    auto weights = hybrid_add_weights(tiles, groups, inputs, count, seed);
    for (int warp = 0; warp < count; ++warp)
        for (int m = 0; m < tiles; ++m)
            for (int row = 0; row < 16; ++row)
                for (int k = 0; k < 16; ++k)
                    if ((k - row + 16) % 16 >= tensor_fanin)
                        weights[size_t(warp) * weight_stride + m * 256 + row * 16 + k] = 0;
    return weights;
}

struct State {
    const size_t box_words;
    DeviceBuffer<uint32_t> plan{plan_words};
    DeviceBuffer<uint32_t> boxes{box_words};
    DeviceBuffer<uint32_t> sweeps{blocks};
    std::vector<uint32_t> compiled_plan;

    explicit State(bool relay) : box_words(relay ? mailbox_word_offset<true>(roi_count)
                                               : mailbox_word_offset<false>(roi_count)) {}

    void prepare(const uint32_t* host_plan) {
        if (compiled_plan.size() == plan_words &&
            std::equal(compiled_plan.begin(), compiled_plan.end(), host_plan)) return;
        compiled_plan.assign(host_plan, host_plan + plan_words);
        CUDA(cudaMemcpy(plan.data, host_plan, plan_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    void clear_boxes() {
        CUDA(cudaMemsetAsync(boxes.data, 0, box_words * sizeof(uint32_t), nullptr));
    }
};
SweepStats last_sweeps{};
} // namespace

extern "C" region_snn::Shape region_shape() {
    return {blocks, block_warps, total_cells, plan_words};
}

extern "C" int region_build_plan(uint32_t* out, size_t words) {
    if (out == nullptr || words != plan_words) return 1;
    std::fill_n(out, plan_words, 0u);
    const auto graph = region_graph::build_matched();
    for (int w = 0; w < warps; ++w) {
        uint32_t* dest = out + w * plan_stride;
        const int first = graph.warp_roi_start[w];
        const int end = graph.warp_roi_start[w + 1];
        const int block = w / block_warps;
        const int block_first = graph.block_roi_start[block];
        dest[0] = end - first;
        dest[1] = first;
        dest[2] = block_first;
        std::array<unsigned, roi_count> source_membership{};
        for (int roi = first; roi < end; ++roi) {
            if (graph.neighbors[roi].size() * portal_lanes > current_limit) return 3;
            bool publishes_global = false;
            for (int src : graph.neighbors[roi]) {
                source_membership[src] |= 1u << (current_bits * (roi - first));
                publishes_global |= graph.block[src] != block;
            }
            if (publishes_global) dest[0] |= 1u << (8 + roi - first);
        }
        int lane = 0;
        for (int src = 0; src < roi_count; ++src) if (source_membership[src]) {
            if (lane >= 64) return 2;
            const bool remote = graph.block[src] != block;
            const unsigned idx = remote ? src : src - block_first;
            dest[4 + lane++] = (remote ? remote_flag : 0u) | (idx << route_slot_shift) | source_membership[src];
        }
        if (end == first + 1 && lane > int(relay_detail::lanes)) return 5;
        dest[3] = (lane + 31) / 32;
        if constexpr (scheduler_layout) dest[3] |= (w % block_warps) << 8;
    }
    for (int block = 0; block < blocks; ++block) {
        if constexpr (scheduler_layout >= 4) {
            std::array<uint32_t, block_warps * plan_stride> ordered;
            std::array<int, block_warps> logical{};
            std::array<int, block_warps> cost{};
            std::array<int, 4> assigned{};
            constexpr int relay_cost[] = {0, 60, 120, 180};
            static_assert(scheduler_layout < 8);
            std::array<int, 4> load{relay_cost[scheduler_layout - 4], 0, 0, 0};
            auto* const records = out + size_t(block) * block_warps * plan_stride;
            for (int i = 0; i < block_warps; ++i) {
                logical[i] = i;
                const auto* plan = records + i * plan_stride;
                const int regions = plan[0] & 0xffu;
                const int rows = plan[3] & 0xffu;
                cost[i] = 440 + 8 * (regions - 1) + 6 * (rows - 1);
                for (int row = 0; row < rows; ++row) {
                    std::array<int, 32> banks{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const unsigned route = plan[4 + 32 * row + lane];
                        if (!route) continue;
                        const unsigned slot = (route >> route_slot_shift) & route_slot_limit;
                        const unsigned offset = (route & remote_flag) ? max_regions_per_block : 0;
                        ++banks[(offset + slot) & 31u];
                    }
                    cost[i] += 2 * *std::max_element(banks.begin(), banks.end());
                }
            }
            std::stable_sort(logical.begin(), logical.end(), [&](int a, int b) {
                return cost[a] > cost[b];
            });
            // SM86 measurements use four schedulers. Balance the estimated
            // work between their candidate physical warp-slot sets.
            for (int id : logical) {
                int partition = -1;
                for (int s = 0; s < 4; ++s)
                    if (assigned[s] < 3 && (partition < 0 || load[s] < load[partition])) partition = s;
                const int slot = partition + 4 * assigned[partition]++;
                load[partition] += cost[id];
                std::copy_n(records + id * plan_stride, plan_stride, ordered.data() + slot * plan_stride);
            }
            std::copy(ordered.begin(), ordered.end(), records);
        } else if constexpr (scheduler_layout) {
            std::array<uint32_t, block_warps * plan_stride> ordered;
            std::array<int, block_warps> logical{};
            auto* const records = out + size_t(block) * block_warps * plan_stride;
            for (int i = 0; i < block_warps; ++i) logical[i] = i;
            std::stable_sort(logical.begin(), logical.end(), [&](int a, int b) {
                const auto* left = records + a * plan_stride;
                const auto* right = records + b * plan_stride;
                const unsigned left_rows = left[3] & 0xffu;
                const unsigned right_rows = right[3] & 0xffu;
                if (left_rows != right_rows) return left_rows < right_rows;
                return (left[0] & 0xffu) < (right[0] & 0xffu);
            });
            constexpr std::array<int, 12> relay_light{0, 4, 8, 1, 2, 3, 5, 6, 7, 9, 10, 11};
            constexpr std::array<int, 12> spread_light{0, 4, 1, 2, 3, 5, 6, 8, 7, 9, 10, 11};
            constexpr std::array<int, 12> relay_heavy{1, 2, 3, 5, 6, 7, 9, 10, 11, 0, 4, 8};
            const auto& slots = scheduler_layout == 1 ? relay_light
                : scheduler_layout == 2 ? spread_light : relay_heavy;
            for (int rank = 0; rank < block_warps; ++rank)
                std::copy_n(records + logical[rank] * plan_stride, plan_stride,
                            ordered.data() + slots[rank] * plan_stride);
            std::copy(ordered.begin(), ordered.end(), records);
        }
        std::array<bool, roi_count> remote{};
        for (int roi = graph.block_roi_start[block]; roi < graph.block_roi_start[block + 1]; ++roi)
            for (const int source : graph.neighbors[roi])
                if (graph.block[source] != block) remote[source] = true;
        auto* const dest = out + compute_plan_words + size_t(block) * relay_plan_stride;
        std::fill_n(dest + 1, relay_detail::source_capacity, relay_detail::empty_source);
        unsigned count = 0;
        for (unsigned source = 0; source < roi_count; ++source) if (remote[source]) {
            if (count == relay_detail::source_capacity) return 4;
            dest[1 + count++] = source;
        }
        dest[0] = (count + 31u) & ~31u;
    }
    return 0;
}

extern "C" warp_bench::MixedConfig region_config() {
    const auto mode = dispatch(false, false);
    return config(mode.fn, mode.physical_warps, mode.shared);
}

extern "C" warp_bench::MixedConfig region_relay_config() {
    const auto mode = dispatch(true, false);
    return config(mode.fn, mode.physical_warps, mode.shared);
}

extern "C" region_snn::SweepStats region_relay_sweeps() { return last_sweeps; }

namespace {
State& run_state(bool relay) {
    if (relay) {
        static State state(true);
        return state;
    }
    static State state(false);
    return state;
}

MixedResult run_variant(const uint32_t* plan, uint32_t ticks, uint32_t seed, int poll,
                        int readback, bool relay_mode) {
    const auto mode = dispatch(relay_mode, false);
    const bool known_mode = poll == shared_only || poll == publish_only ||
                            poll == 0 || poll == 1 || poll == 2 || poll == 4 || poll == 8;
    if (plan == nullptr || ticks == 0 || !known_mode ||
        (relay_mode && poll != 1 && poll != publish_only) || !launchable(mode)) return {};
    auto& state = run_state(relay_mode);
    state.prepare(plan);
    auto& r = runner();
    auto& weights = r.weights[{tiles,groups,inputs}];
    weights.prepare(warps, seed, generate_weights);
    r.output.reserve(total_cells);
    state.clear_boxes();
    CUDA(cudaEventRecord(r.start));
    launch(mode, weights.device, state.plan.data, state.boxes.data, r.output.voltage, r.output.spikes,
           ticks, poll, nullptr, relay_mode && readback ? state.sweeps.data : nullptr);
    CUDA(cudaEventRecord(r.end));
    CUDA(cudaEventSynchronize(r.end));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms,r.start,r.end));
    MixedResult result{ms * 1000.,0,0};
    if (readback) {
        if (relay_mode) {
            std::array<uint32_t, blocks> sweeps;
            CUDA(cudaMemcpy(sweeps.data(), state.sweeps.data, sizeof(sweeps), cudaMemcpyDeviceToHost));
            std::sort(sweeps.begin(), sweeps.end());
            last_sweeps = {sweeps.front(), sweeps[blocks / 2], sweeps.back()};
        }
        std::vector<float> voltage(total_cells);
        std::vector<uint32_t> spikes(total_cells);
        CUDA(cudaMemcpy(voltage.data(), r.output.voltage, total_cells * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(spikes.data(), r.output.spikes, total_cells * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        result.digest = 14695981039346656037ULL;
        for (size_t i = 0; i < total_cells; ++i) {
            uint32_t bits;
            memcpy(&bits, voltage.data() + i, sizeof(bits));
            result.digest = (result.digest ^ bits) * 1099511628211ULL;
            result.digest = (result.digest ^ spikes[i]) * 1099511628211ULL;
            result.last_spike_count += spikes[i];
        }
    }
    return result;
}

int check_variant(const uint32_t* plan, unsigned ticks, bool relay_mode) {
    const auto mode = dispatch(relay_mode, true);
    if (plan == nullptr || !launchable(mode)) return 2;
    State state(relay_mode);
    state.prepare(plan);
    const auto graph = region_graph::build_matched();
    constexpr size_t cuda_bias_offset = tiles * 256 + tensor_cells + groups * inputs * 32;
    std::vector<float> host_weights(size_t(warps) * weight_stride, 0.f);
    for (int warp = 0; warp < warps; ++warp) {
        float* weights = host_weights.data() + size_t(warp) * weight_stride;
        std::fill_n(weights + tiles * 256, tensor_cells, -0.25f);
        std::fill_n(weights + cuda_bias_offset, groups * 32, -0.25f);
    }
    DeviceBuffer<float> weights(host_weights.size()), voltage(total_cells);
    DeviceBuffer<uint32_t> spikes(total_cells), counts(roi_count);
    CUDA(cudaMemcpy(weights.data, host_weights.data(), host_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::array<float, portal_lanes> active, quiet;
    active.fill(1.25f);
    quiet.fill(-0.25f);
    auto portal_bias = [&](int roi) {
        return weights.data + size_t(graph.warp[roi]) * weight_stride +
               cuda_bias_offset + size_t(graph.cuda_first[roi]) * 32;
    };
    std::array<unsigned, roi_count> observed{};
    uint64_t verified_shared = 0, verified_remote = 0;
    bool checked_poll_controls = false;
    ticks = std::max(64u, ticks);
    for (int source = 0; source < roi_count; ++source) {
        if (source > 0)
            CUDA(cudaMemcpyAsync(portal_bias(source - 1), quiet.data(), sizeof(quiet), cudaMemcpyHostToDevice, nullptr));
        CUDA(cudaMemcpyAsync(portal_bias(source), active.data(), sizeof(active), cudaMemcpyHostToDevice, nullptr));
        state.clear_boxes();
        CUDA(cudaMemsetAsync(counts.data, 0xff, roi_count * sizeof(uint32_t), nullptr));
        // A bounded retry increases overlap for a positive marker when a
        // cooperative launch happens to schedule its producer late.
        bool passed = false;
        for (unsigned marker_ticks : {ticks, std::max(512u, ticks)}) {
            launch(mode, weights.data, state.plan.data, state.boxes.data, voltage.data, spikes.data,
                   marker_ticks, 1, counts.data);
            CUDA(cudaMemcpy(observed.data(), counts.data, roi_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            passed = true;
            for (int target = 0; target < roi_count; ++target) {
                const bool expected = std::binary_search(graph.neighbors[source].begin(), graph.neighbors[source].end(), target);
                if ((expected && observed[target] != 0 && observed[target] != portal_lanes) ||
                    (!expected && observed[target] != 0)) {
                    std::fprintf(stderr, "wrong region marker source=%d target=%d mask popcount=%u\n",
                                 source,target,observed[target]);
                    return 3;
                }
                if (expected && observed[target] == 0) passed = false;
            }
            if (passed) break;
            state.clear_boxes();
        }
        if (!passed) {
            std::fprintf(stderr,"incomplete region marker source=%d\n",source);
            return 4;
        }
        const auto& targets = graph.neighbors[source];
        const auto is_remote = [&](int target) { return graph.block[source] != graph.block[target]; };
        if (!checked_poll_controls && std::any_of(targets.begin(), targets.end(), is_remote)) {
            // Holding relay mirrors at zero must leave every compute warp running.
            const std::vector<std::pair<int, unsigned>> controls = relay_mode
                ? std::vector<std::pair<int, unsigned>>{{publish_only, 512}}
                : std::vector<std::pair<int, unsigned>>{{shared_only, 512}, {publish_only, 512}, {8, 512}, {8, 513}};
            for (const auto [period, steps] : controls) {
                state.clear_boxes();
                CUDA(cudaMemsetAsync(counts.data, 0xff, roi_count * sizeof(uint32_t), nullptr));
                launch(mode, weights.data, state.plan.data, state.boxes.data, voltage.data,
                       spikes.data, steps, period, counts.data);
                CUDA(cudaMemcpy(observed.data(), counts.data, roi_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                const bool read_remote = period > 0 && (steps - 1) % period == 0;
                for (int target = 0; target < roi_count; ++target) {
                    const bool active_edge = std::binary_search(targets.begin(), targets.end(), target);
                    const unsigned expected = active_edge && (read_remote || !is_remote(target)) ? portal_lanes : 0;
                    if (observed[target] != expected) {
                        std::fprintf(stderr,
                                     "wrong poll control source=%d target=%d poll=%d steps=%u observed=%u expected=%u\n",
                                     source, target, period, steps, observed[target], expected);
                        return 5;
                    }
                }
            }
            checked_poll_controls = true;
        }
        for (int target : graph.neighbors[source])
            (graph.block[source] == graph.block[target] ? verified_shared : verified_remote)++;
    }
    if (!checked_poll_controls) return 6;
    std::fprintf(stderr,"region_check mode=%s neurons=%zu portal_lanes=%d verified_sources=%d shared_edges=%llu remote_edges=%llu %s=pass\n",
                 relay_mode ? "relay" : "direct", total_cells,portal_lanes,roi_count,
                 static_cast<unsigned long long>(verified_shared),static_cast<unsigned long long>(verified_remote),
                 relay_mode ? "frozen_mirror_all_warps_complete" : "poll_controls");
    return 0;
}
} // namespace

extern "C" warp_bench::MixedResult region_run(const uint32_t* plan, uint32_t ticks, uint32_t seed,
                                               int poll, int readback) {
    return run_variant(plan, ticks, seed, poll, readback, false);
}

extern "C" warp_bench::MixedResult region_relay_run(const uint32_t* plan, uint32_t ticks, uint32_t seed,
                                                     int poll, int readback) {
    return run_variant(plan, ticks, seed, poll, readback, true);
}

extern "C" int region_check(const uint32_t* plan, unsigned ticks, unsigned /*seed*/) {
    return check_variant(plan, ticks, false);
}

extern "C" int region_relay_check(const uint32_t* plan, unsigned ticks, unsigned /*seed*/) {
    return check_variant(plan, ticks, true);
}
