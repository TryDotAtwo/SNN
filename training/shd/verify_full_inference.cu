#include "full_forward.cuh"
#include "full_inference.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace shape = shd::full;
constexpr int ticks = 100;
constexpr int bins = ticks / full_shd::inference_bin_ticks;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> class Buffer {
public:
    explicit Buffer(size_t count) : count_(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)));
    }
    ~Buffer() { cudaFree(pointer_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* get() const { return pointer_; }

    void upload(const T* input) const {
        check(cudaMemcpy(pointer_, input, count_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> output(count_);
        check(cudaMemcpy(output.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return output;
    }

private:
    size_t count_;
    T* pointer_ = nullptr;
};

void freeze_portals(const shape::Graph& graph, float* weights) {
    for (const auto& roi : graph.regions) {
        const auto& pair = graph.cuda_pairs[roi.first_pair];
        for (int lane = 0; lane < shape::portal_lanes; ++lane) {
            weights[pair.first_weight + lane] = 0.0f;
            weights[pair.first_weight + shape::lanes + lane] = 0.0f;
            weights[pair.first_bias + lane] = -0.5f;
        }
    }
}

// The training writer stores [native slab, affine readout, FP32 master thresholds].
// This fixture compares raw spike counts upstream of the readout.
constexpr size_t threshold_offset = shape::parameters + 20 * (bins * shape::regions_count + 1);
constexpr size_t checkpoint_words = threshold_offset + full_shd::threshold_modules;
static_assert(checkpoint_words == 3604356 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::vector<float> load_checkpoint(const char* path, bool trained_leak) {
    const size_t total = checkpoint_words + (trained_leak ? full_shd::threshold_modules : 0);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != std::streamoff(total * sizeof(float)))
        throw std::runtime_error("incorrect module checkpoint length for selected leak mode");
    std::vector<unsigned char> bytes(total * sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("failed to read checkpoint");
    std::vector<float> words(total);
    for (size_t i = 0; i < words.size(); ++i) {
        const auto* b = &bytes[i * sizeof(float)];
        const uint32_t raw = uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
        std::memcpy(&words[i], &raw, sizeof(raw));
    }
    for (size_t i = threshold_offset; i < checkpoint_words; ++i)
        if (!(words[i] >= full_shd::min_threshold && words[i] <= full_shd::max_threshold))
            throw std::runtime_error("invalid trained module threshold");
    for (size_t i = checkpoint_words; i < total; ++i)
        if (!(words[i] >= full_shd::min_leak && words[i] <= full_shd::max_leak))
            throw std::runtime_error("invalid trained module leak");
    return words;
}

void verify(const char* checkpoint_path, bool trained_leak) {
    const auto graph = shape::make_graph();
    std::vector<float> weights(shape::parameters);
    std::vector<float> checkpoint;
    if (checkpoint_path) {
        checkpoint = load_checkpoint(checkpoint_path, trained_leak);
        std::copy_n(checkpoint.begin(), weights.size(), weights.begin());
        std::printf("fixture=trained_module checkpoint=%s floats=%zu thresholds=%d synthetic_drive=1 "
                    "portal_input_weights=0 portal_bias=-0.5 readout=unused\n",
                    checkpoint_path, checkpoint.size(), full_shd::threshold_modules);
    } else {
        full_shd::native_initial_weights(weights.data(), 1);
    }
    // Every portal starts at zero and receives a strictly negative drive. Both
    // asynchronous forward paths therefore observe only empty publications.
    freeze_portals(graph, weights.data());
    std::vector<half> input(ticks * shape::regions_count);
    for (int t = 0; t < ticks; ++t) {
        for (int roi = 0; roi < shape::regions_count; ++roi) {
            float drive = ((t / 5 + roi) % 3) * 0.0625f;
            input[t * shape::regions_count + roi] = __float2half_rn(drive);
        }
    }
    std::vector<uint32_t> plan(full_shd::native_plan_words());
    if (full_shd::native_plan(plan.data(), plan.size())) throw std::runtime_error("native route plan failed");

    const Buffer<float> weights_gpu(weights.size()), final_v(shape::neurons);
    const Buffer<half> input_gpu(input.size()), tape(size_t(ticks) * shape::neurons);
    const Buffer<uint32_t> plan_gpu(plan.size()), boxes(full_shd::native_mailbox_words());
    const Buffer<uint32_t> final_spikes(shape::neurons), counts(bins * shape::regions_count);
    weights_gpu.upload(weights.data());
    input_gpu.upload(input.data());
    plan_gpu.upload(plan.data());
    using Mode = full_shd::ThresholdMode;
    using Access = full_shd::ThresholdAccess;
    using DecayMode = full_shd::LeakMode;
    using DecayAccess = full_shd::LeakAccess;
    const Buffer<float> leak_master(full_shd::threshold_modules);
    const Buffer<half> leak_packed(full_shd::threshold_modules);
    const Buffer<float> master_gpu(full_shd::threshold_modules);
    const Buffer<half> packed(full_shd::threshold_modules);
    std::vector<uint32_t> previous;
    using Case = std::pair<Mode, DecayMode>;
    const Case cases[] = {{Mode::Fixed, DecayMode::Fixed}, {Mode::Shared, DecayMode::Fixed},
        {Mode::PerModule, DecayMode::Fixed}, {Mode::PerModule, DecayMode::Shared},
        {Mode::PerModule, DecayMode::PerModule}};
    for (const auto& [mode, leak_mode] : cases) {
        if (checkpoint_path && (mode != Mode::PerModule ||
            leak_mode != (trained_leak ? DecayMode::PerModule : DecayMode::Fixed))) continue;
        std::vector<float> master(full_shd::threshold_modules);
        if (checkpoint_path) {
            std::copy_n(checkpoint.begin() + threshold_offset, master.size(), master.begin());
        } else for (int i = 0; i < full_shd::threshold_modules; ++i) {
            // Both low and high half of each CUDA pair must see the correct
            // logical group, including on scheduler-reordered warps.
            master[i] = mode == Mode::Fixed ? 1.0f : mode == Mode::Shared ? 0.85f :
                0.70f + float((i * 13 + i / full_shd::thresholds_per_warp) % 43) * 0.012f;
        }
        master_gpu.upload(master.data());
        check(full_shd::prepare_inference_thresholds(master_gpu.get(), mode, packed.get()));
        const auto packed_host = packed.download();
        for (size_t i = 0; i < master.size(); ++i)
            if (__half_as_ushort(packed_host[i]) != __half_as_ushort(__float2half_rn(master[i])))
                throw std::runtime_error("inference threshold table does not match FP16 master rounding");
        check(full_shd::upload_inference_constant_thresholds(packed.get()));
        if (leak_mode != DecayMode::Fixed) {
            std::vector<float> values(full_shd::threshold_modules);
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = trained_leak ? checkpoint[checkpoint_words + i] :
                    leak_mode == DecayMode::Shared ? 0.87f :
                    0.70f + 0.006f * float((11 * i + i / full_shd::thresholds_per_warp) % 45);
            leak_master.upload(values.data());
            check(full_shd::prepare_inference_leaks(leak_master.get(), leak_mode, leak_packed.get()));
            const auto image = leak_packed.download();
            for (size_t i = 0; i < values.size(); ++i)
                if (__half_as_ushort(image[i]) != __half_as_ushort(__float2half_rn(values[i])))
                    throw std::runtime_error("inference leak table does not match FP16 master rounding");
            check(full_shd::upload_inference_constant_leaks(leak_packed.get()));
        }
        check(full_shd::configure_native_forward(mode, leak_mode));
        check(full_shd::native_forward(weights_gpu.get(), plan_gpu.get(), boxes.get(), final_v.get(),
                                       final_spikes.get(), ticks, input_gpu.get(), tape.get(), nullptr,
                                       {mode, master_gpu.get()}, {leak_mode, leak_master.get()}));
        const auto raw = tape.download();
        std::vector<uint32_t> expected(bins * shape::regions_count, 0);
        for (int t = 0; t < ticks; ++t) {
            const half* frame = raw.data() + size_t(t) * shape::neurons;
            auto fired = [&](int cell) {
                return __half2float(frame[cell]) >= __half2float(packed_host[full_shd::threshold_module(cell)]);
            };
            for (const auto& roi : graph.regions)
                for (int lane = 0; lane < shape::portal_lanes; ++lane)
                    if (fired(roi.portal_cell + lane))
                        throw std::runtime_error("parity check received a nonempty portal publication");
            auto* bin = expected.data() + (t / full_shd::inference_bin_ticks) * shape::regions_count;
            for (int cell = 0; cell < shape::neurons; ++cell) bin[graph.neuron_roi[cell]] += fired(cell);
        }
        std::vector<std::pair<Access, DecayAccess>> placements;
        if (leak_mode == DecayMode::Fixed) {
            if (mode == Mode::Fixed) placements.emplace_back(Access::Fixed, DecayAccess::Fixed);
            if (mode != Mode::PerModule) placements.emplace_back(Access::Uniform, DecayAccess::Fixed);
            placements.emplace_back(Access::Registers, DecayAccess::Fixed);
            placements.emplace_back(Access::Constant, DecayAccess::Fixed);
        } else {
            if (leak_mode == DecayMode::Shared) placements.emplace_back(Access::Constant, DecayAccess::Uniform);
            placements.emplace_back(Access::Constant, DecayAccess::Registers);
            placements.emplace_back(Access::Constant, DecayAccess::Constant);
        }
        for (const auto& [access, leak_access] : placements) {
            check(full_shd::configure_native_inference(access, leak_access));
            check(full_shd::native_inference(weights_gpu.get(), plan_gpu.get(), boxes.get(), ticks,
                                             input_gpu.get(), counts.get(), access, packed.get(), leak_access,
                                             leak_packed.get()));
            const auto actual = counts.download();
            auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
            if (mismatch.first != actual.end()) {
                const auto i = std::distance(actual.begin(), mismatch.first);
                std::fprintf(stderr, "mode=%d access=%d leak=%d leak_access=%d bin=%td roi=%td inference=%u tape=%u\n",
                             int(mode), int(access), int(leak_mode), int(leak_access), i / shape::regions_count, i % shape::regions_count,
                             *mismatch.first, *mismatch.second);
                throw std::runtime_error("inference count mismatch");
            }
        }
        const auto total = std::accumulate(expected.begin(), expected.end(), uint64_t{0});
        if (expected == previous || total == 0 || std::equal(expected.begin(), expected.begin() + shape::regions_count,
                                                              expected.begin() + shape::regions_count))
            throw std::runtime_error("threshold verification stimulus lacked spatial/temporal discrimination");
        previous = expected;
        std::printf("mode=%d leak=%d placements=%zu bins=%d roi=%d matching_counts=%zu spikes=%llu portal_spikes=0\n",
                    int(mode), int(leak_mode), placements.size(), bins, shape::regions_count,
                    expected.size(), static_cast<unsigned long long>(total));
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool trained_leak = argc == 3 && !std::strcmp(argv[1], "--leak-checkpoint");
        if (!trained_leak && argc > 2)
            throw std::runtime_error("usage: verify_full_inference [trained_thresholds.f32le | --leak-checkpoint trained_leak.f32le]");
        verify(trained_leak ? argv[2] : argc == 2 ? argv[1] : nullptr, trained_leak);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

