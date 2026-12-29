#include <torch/torch.h>
#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_norm.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/cuda.h>
#ifdef SPIK_WITH_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef SPIK_WITH_CUDA
void spik_lif_cuda_forward(const at::Tensor&, at::Tensor&, at::Tensor&);
void spik_lif_cuda_backward(const at::Tensor&, const at::Tensor&, at::Tensor&, float);
#endif

namespace {
using torch::Tensor;
namespace nn = torch::nn;
namespace F = torch::nn::functional;
constexpr int64_t kHeads = 8;
constexpr int64_t kClasses = 20;
constexpr int64_t kFeatures = 140;
constexpr int64_t kTicks = 100;
constexpr int64_t kWindow = 20;
constexpr int64_t kMatchedNeurons = 1059840;
constexpr float kReset = 0.5f;
constexpr float kThreshold = 1.0f;
constexpr float kDecay = 0.5f;
constexpr float kPiOverTwo = 1.5707963267948966f;
constexpr float kAuthorSurrogateAlpha = 5.0f;
// Forward is invoked on the runner thread; its chosen slope is saved before
// autograd can dispatch the custom backward to a separate worker.
thread_local float surrogate_alpha = kAuthorSurrogateAlpha;

void lif_cpu_forward(const Tensor& input, Tensor& output, Tensor& voltage) {
    const auto ticks = input.size(0);
    const auto lanes = input.numel() / ticks;
    auto x = input.const_data_ptr<float>();
    auto y = output.mutable_data_ptr<float>();
    auto u = voltage.defined() ? voltage.mutable_data_ptr<float>() : nullptr;
    std::vector<float> state(lanes, kReset);
    for (int64_t t = 0; t < ticks; ++t) {
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const int64_t i = t * lanes + lane;
            const auto v = state[lane];
            const auto pre = v - (v - kReset) * kDecay + x[i];
            const bool spike = pre >= kThreshold;
            y[i] = spike;
            if (u) u[i] = pre;
            state[lane] = spike ? kReset : pre;
        }
    }
}

void lif_cpu_backward(const Tensor& upstream, const Tensor& voltage, Tensor& gradient, float alpha) {
    const auto ticks = upstream.size(0);
    const auto lanes = upstream.numel() / ticks;
    auto dy = upstream.const_data_ptr<float>();
    auto u = voltage.const_data_ptr<float>();
    auto dx = gradient.mutable_data_ptr<float>();
    std::vector<float> next(lanes);
    const float atan_scale = alpha * kPiOverTwo;
    for (int64_t t = ticks; t-- > 0;) {
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const int64_t i = t * lanes + lane;
            const float a = atan_scale * (u[i] - kThreshold);
            const float from_spike = dy[i] * (0.5f * alpha / (1.0f + a * a));
            next[lane] = from_spike + (u[i] < kThreshold ? kDecay * next[lane] : 0.0f);
            dx[i] = next[lane];
        }
    }
}

struct Lif : torch::autograd::Function<Lif> {
    static Tensor forward(torch::autograd::AutogradContext* context, Tensor input, bool save, float alpha) {
        TORCH_CHECK(input.dim() >= 2 && input.size(0) > 0 && input.numel() > 0, "LIF expects nonempty [T,...]");
        TORCH_CHECK(input.numel() <= INT32_MAX, "LIF exceeds supported CUDA indexing");
        auto output = torch::empty_like(input);
        auto voltage = save ? torch::empty_like(input) : Tensor();
        if (input.is_cuda()) {
#ifdef SPIK_WITH_CUDA
            spik_lif_cuda_forward(input, output, voltage);
#else
            TORCH_CHECK(false, "this build has no CUDA LIF");
#endif
        } else {
            lif_cpu_forward(input, output, voltage);
        }
        if (save) {
            context->save_for_backward({voltage});
            context->saved_data["surrogate_alpha"] = double(alpha);
        }
        return output;
    }

    static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* context,
                                                 torch::autograd::tensor_list gradients) {
        auto voltage = context->get_saved_variables().at(0);
        const auto alpha = static_cast<float>(context->saved_data.at("surrogate_alpha").toDouble());
        auto upstream = gradients.at(0).contiguous();
        auto gradient = torch::empty_like(upstream);
        if (upstream.is_cuda()) {
#ifdef SPIK_WITH_CUDA
            spik_lif_cuda_backward(upstream, voltage, gradient, alpha);
#else
            TORCH_CHECK(false, "this build has no CUDA LIF");
#endif
        } else {
            lif_cpu_backward(upstream, voltage, gradient, alpha);
        }
        return {gradient, Tensor(), Tensor()};
    }
};

Tensor lif(const Tensor& input, float alpha = surrogate_alpha) {
    auto fp32 = input.to(torch::kFloat32).contiguous();
    const auto save = torch::GradMode::is_enabled() && fp32.requires_grad();
    return Lif::apply(fp32, save, alpha);
}

// SpikingJelly Dropout in the author model holds the same mask across all ticks.
Tensor spike_dropout(const Tensor& x, double p, bool training) {
    if (!training) return x;
    return x * (torch::rand({1, x.size(1), x.size(2)}, x.options()) >= p).to(x.scalar_type()) / (1.0 - p);
}

Tensor batch_norm(nn::BatchNorm1d& module, const Tensor& x, bool training, bool track) {
    const auto flat = x.reshape({-1, x.size(-1)});
    if (!training || track) return module(flat).reshape_as(x);
    return F::batch_norm(flat, Tensor(), Tensor(),
                         F::BatchNormFuncOptions().weight(module->weight).bias(module->bias).training(true))
        .reshape_as(x);
}

nn::Linear pointwise(int64_t in, int64_t out, bool bias = false) {
    return nn::Linear(nn::LinearOptions(in, out).bias(bias));
}

nn::Conv1d temporal(int64_t width, int64_t kernel) {
    return nn::Conv1d(nn::Conv1dOptions(width, width, kernel).padding(kernel / 2).groups(width).bias(false));
}

Tensor temporal_conv(nn::Conv1d& conv, const Tensor& x) {
    return conv(x.permute({1, 2, 0})).permute({2, 0, 1});
}

struct SeeImpl : nn::Module {
    explicit SeeImpl(int64_t width) {
        embed = register_module("embed", pointwise(kFeatures, width, true));
        dw = register_module("dw", temporal(width, 7));
        linear = register_module("linear", pointwise(width, width));
        bn1 = register_module("bn1", nn::BatchNorm1d(width));
        bn2 = register_module("bn2", nn::BatchNorm1d(width));
    }
    Tensor forward(const Tensor& x, bool track = true) {
        auto first = lif(batch_norm(bn1, temporal_conv(dw, embed(x)), is_training(), track));
        first = spike_dropout(first, 0.1, is_training());
        auto second = lif(batch_norm(bn2, linear(first), is_training(), track));
        return first + spike_dropout(second, 0.1, is_training());
    }
    nn::Linear embed{nullptr}, linear{nullptr};
    nn::Conv1d dw{nullptr};
    nn::BatchNorm1d bn1{nullptr}, bn2{nullptr};
};
TORCH_MODULE(See);

struct AttentionImpl : nn::Module {
    explicit AttentionImpl(int64_t width) : width(width), head_dim(width / kHeads) {
        query = register_module("query", pointwise(width, width));
        key = register_module("key", pointwise(width, width));
        value = register_module("value", pointwise(width, width));
        mix = register_module("mix", pointwise(width, width));
        project = register_module("project", pointwise(width, width));
        bnq = register_module("bnq", nn::BatchNorm1d(width));
        bnk = register_module("bnk", nn::BatchNorm1d(width));
        bnv = register_module("bnv", nn::BatchNorm1d(width));
        bnm = register_module("bnm", nn::BatchNorm1d(width));
        bnp = register_module("bnp", nn::BatchNorm1d(width));
        value_point = register_module("value_point", nn::Conv2d(nn::Conv2dOptions(kHeads, kHeads, 1).bias(false)));
        value_temporal = register_module("value_temporal", nn::Conv2d(
            nn::Conv2dOptions(kHeads, kHeads, {9, 1}).padding({4, 0}).groups(kHeads).bias(false)));
    }
    Tensor forward(const Tensor& x, const Tensor& mask, const Tensor& low, const Tensor& high, bool track) {
        const auto t = x.size(0);
        const auto b = x.size(1);
        const auto head = lif(x);
        const auto q = lif(batch_norm(bnq, query(head), is_training(), track));
        const auto k = lif(batch_norm(bnk, key(head), is_training(), track));
        const auto v = lif(batch_norm(bnv, value(head), is_training(), track));
        const auto qk = (q + k) * mask;
        const auto prefix = torch::cat({torch::zeros_like(qk.slice(0, 0, 1)), qk.cumsum(0)}, 0);
        const auto centered = prefix.index_select(0, high) - prefix.index_select(0, low);
        const auto local = lif(centered / std::sqrt(head_dim * (2 * kWindow + 1)));
        const auto global = lif(prefix.slice(0, t, t + 1) / std::sqrt(head_dim * kTicks));
        const auto multi_view = spike_dropout(local * v + global * v, 0.1, is_training());
        auto context = v.reshape({t, b, kHeads, head_dim}).permute({1, 2, 0, 3});
        context = value_temporal(value_point(context)).permute({2, 0, 1, 3}).reshape({t, b, width});
        context = lif(context);
        auto merged = lif(batch_norm(bnm, mix(multi_view), is_training(), track));
        merged = spike_dropout(merged, 0.1, is_training()) + context;
        return spike_dropout(lif(batch_norm(bnp, project(merged), is_training(), track)), 0.1, is_training());
    }
    int64_t width, head_dim;
    nn::Linear query{nullptr}, key{nullptr}, value{nullptr}, mix{nullptr}, project{nullptr};
    nn::BatchNorm1d bnq{nullptr}, bnk{nullptr}, bnv{nullptr}, bnm{nullptr}, bnp{nullptr};
    nn::Conv2d value_point{nullptr}, value_temporal{nullptr};
};
TORCH_MODULE(Attention);

struct ScrImpl : nn::Module {
    ScrImpl(int64_t width, int64_t hidden) {
        point1 = register_module("point1", pointwise(width, width, true));
        point2 = register_module("point2", pointwise(width, width, true));
        expand = register_module("expand", pointwise(width, hidden));
        contract = register_module("contract", pointwise(hidden, width));
        dw = register_module("dw", temporal(hidden / 2, 31));
        bnp1 = register_module("bnp1", nn::BatchNorm1d(width));
        bna = register_module("bna", nn::BatchNorm1d(hidden));
        bnd = register_module("bnd", nn::BatchNorm1d(hidden / 2));
        bnc = register_module("bnc", nn::BatchNorm1d(width));
        bnp2 = register_module("bnp2", nn::BatchNorm1d(width));
    }
    Tensor forward(const Tensor& x, bool track) {
        auto a = spike_dropout(lif(batch_norm(bnp1, point1(x), is_training(), track)), 0.1, is_training());
        a = spike_dropout(lif(batch_norm(bna, expand(a), is_training(), track)), 0.1, is_training());
        auto branches = a.chunk(2, -1);
        const auto filtered = lif(batch_norm(bnd, temporal_conv(dw, branches[0]), is_training(), track));
        a = torch::cat({branches[1], spike_dropout(filtered, 0.1, is_training())}, -1);
        a = spike_dropout(lif(batch_norm(bnc, contract(a), is_training(), track)), 0.1, is_training());
        return spike_dropout(lif(batch_norm(bnp2, point2(a), is_training(), track)), 0.1, is_training());
    }
    nn::Linear point1{nullptr}, point2{nullptr}, expand{nullptr}, contract{nullptr};
    nn::Conv1d dw{nullptr};
    nn::BatchNorm1d bnp1{nullptr}, bna{nullptr}, bnd{nullptr}, bnc{nullptr}, bnp2{nullptr};
};
TORCH_MODULE(Scr);

struct BlockImpl : nn::Module {
    BlockImpl(int64_t width, int64_t hidden) {
        attention = register_module("attention", Attention(width));
        scr = register_module("scr", Scr(width, hidden));
    }
    Tensor forward(const Tensor& input, const Tensor& mask, const Tensor& low, const Tensor& high, bool track = true) {
        const auto x = input + attention(input, mask, low, high, track);
        return x + scr(x, track);
    }
    Attention attention{nullptr};
    Scr scr{nullptr};
};
TORCH_MODULE(Block);

struct Shape {
    int64_t width, hidden, depth;
    int64_t per_tick() const { return 2 * width + depth * (11 * width + 3 * hidden / 2); }
    int64_t per_clip() const { return width * depth; }
    int64_t parameters() const {
        return depth * (7 * width * width + 2 * width * hidden + 18 * width + 37 * hidden / 2 + 136)
            + width * width + 172 * width;
    }
};
constexpr Shape kMatched{384, 512, 197};
constexpr Shape kWide{192, 21248, 31};
constexpr Shape kShallow{192, 86752, 8};
constexpr Shape kShallow2{96, 352448, 2};
constexpr Shape kShallow1{96, 705664, 1};
constexpr Shape kRatioOne{1152, 1152, 68};
constexpr Shape kCanonical{128, 128, 1};

struct CommanderImpl : nn::Module {
    explicit CommanderImpl(Shape shape) {
        see = register_module("see", See(shape.width));
        for (int64_t i = 0; i < shape.depth; ++i) {
            blocks.push_back(register_module("block_" + std::to_string(i), Block(shape.width, shape.hidden)));
        }
        head = register_module("head", pointwise(shape.width, kClasses));
        // Preserve the Xavier weight distribution. Pointwise matrices have the same
        // fan-in/fan-out as the author's ungrouped one-tap Conv1d.
        for (const auto& p : parameters()) {
            if (p.dim() > 1) nn::init::xavier_uniform_(p);
        }
    }
    Tensor encode(const Tensor& x, const Tensor& mask, const Tensor& low, const Tensor& high) {
        auto features = see(x);
        for (auto& block : blocks) features = block(features, mask, low, high);
        return features;
    }
    Tensor class_logits(const Tensor& features) {
        return head(spike_dropout(features, 0.1, is_training())).to(torch::kFloat32);
    }
    Tensor decode(const Tensor& features) {
        return class_logits(features).softmax(-1).sum(0);
    }
    See see{nullptr};
    std::vector<Block> blocks;
    nn::Linear head{nullptr};
};
TORCH_MODULE(Commander);

struct Sequence {
    Tensor x, mask, low, high;
};

Sequence make_sequence(const Tensor& batch) {
    auto x = batch.transpose(0, 1).contiguous();
    const auto t = x.size(0);
    const auto pos = torch::arange(t, batch.options().dtype(torch::kInt64));
    const auto length = ((x.ne(0).any(-1).to(torch::kInt64)) * (pos + 1).unsqueeze(-1)).amax(0);
    const auto mask = (pos.unsqueeze(-1) < length.unsqueeze(0)).unsqueeze(-1);
    return {x, mask, (pos - kWindow).clamp_min(0), (pos + kWindow + 1).clamp_max(t)};
}

struct Dataset {
    Tensor frames, targets;
    std::vector<uint8_t> host_targets;

    static Dataset load(const std::string& path, const torch::Device& device) {
        std::ifstream file(path, std::ios::binary);
        char header[24]{};
        file.read(header, sizeof(header));
        if (!file || std::string(header, 8) != "SHDBIN01") throw std::runtime_error("invalid SHDBIN01: " + path);
        const auto u32 = [&](int i) {
            return uint32_t(uint8_t(header[i])) | uint32_t(uint8_t(header[i + 1])) << 8
                | uint32_t(uint8_t(header[i + 2])) << 16 | uint32_t(uint8_t(header[i + 3])) << 24;
        };
        const auto n = u32(8);
        if (!n || u32(12) != kTicks || u32(16) != kFeatures || u32(20) != kClasses
            || std::filesystem::file_size(path) != sizeof(header) + uint64_t(n) * (1 + kFeatures * kTicks)) {
            throw std::runtime_error("invalid 100×140 SHD shape or file size: " + path);
        }
        std::vector<uint8_t> labels(n);
        auto frames = torch::empty({n, kTicks, kFeatures}, torch::kUInt8);
        file.read(reinterpret_cast<char*>(labels.data()), n);
        file.read(reinterpret_cast<char*>(frames.mutable_data_ptr<uint8_t>()), frames.numel());
        if (!file || *std::max_element(labels.begin(), labels.end()) >= kClasses)
            throw std::runtime_error("invalid SHD frame or label data: " + path);
        auto targets = torch::from_blob(labels.data(), {n}, torch::kUInt8).to(device, torch::kInt64);
        return {frames.to(device), targets, std::move(labels)};
    }
};

void shuffle(std::vector<int64_t>& rows, uint64_t& seed) {
    for (size_t tail = rows.size(); tail > 1; --tail) {
        seed += UINT64_C(0x9e3779b97f4a7c15);
        auto value = seed;
        value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
        value ^= value >> 31;
        std::swap(rows[tail - 1], rows[value % tail]);
    }
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> split_train(const Dataset& data) {
    std::vector<std::vector<int64_t>> by_class(kClasses);
    for (size_t i = 0; i < data.host_targets.size(); ++i) by_class[data.host_targets[i]].push_back(i);
    std::vector<int64_t> train, validation;
    uint64_t seed = 20261203;
    for (auto& rows : by_class) {
        if (rows.size() < 2) throw std::runtime_error("stratified split requires two examples of each class");
        shuffle(rows, seed);
        const auto count = std::max<size_t>((rows.size() + 5) / 10, 1);
        validation.insert(validation.end(), rows.begin(), rows.begin() + count);
        train.insert(train.end(), rows.begin() + count, rows.end());
    }
    std::sort(validation.begin(), validation.end());
    return {train, validation};
}

enum class Mode { Full, Readout, Random, Benchmark };
enum class Precision { FP32, TF32, BF16, FP16 };

const char* precision_name(Precision precision) {
    switch (precision) {
        case Precision::FP32: return "fp32";
        case Precision::TF32: return "tf32";
        case Precision::BF16: return "bf16";
        case Precision::FP16: return "fp16";
    }
    throw std::runtime_error("unexpected precision");
}

class Autocast {
public:
    Autocast(Precision precision, bool frozen)
        : mixed((precision == Precision::BF16 || precision == Precision::FP16)
                && !at::autocast::is_autocast_enabled(at::kCUDA)) {
        if (!mixed) return;
        at::autocast::increment_nesting();
        at::autocast::set_autocast_dtype(at::kCUDA, precision == Precision::BF16 ? at::kBFloat16 : at::kHalf);
        at::autocast::set_autocast_cache_enabled(frozen);
        at::autocast::set_autocast_enabled(at::kCUDA, true);
    }
    ~Autocast() {
        if (!mixed) return;
        if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
        at::autocast::set_autocast_enabled(at::kCUDA, false);
        at::autocast::set_autocast_cache_enabled(true);
    }
    Autocast(const Autocast&) = delete;
    Autocast& operator=(const Autocast&) = delete;
private:
    bool mixed;
};

Tensor classification_loss(const Tensor& summed_scores, const Tensor& target, double temperature) {
    return F::cross_entropy(temperature == 1.0 ? summed_scores : summed_scores / temperature, target);
}

// Each stage initially runs without autograd. Replay in reverse reuses the exact
// dropout masks and batch statistics while updating running statistics only once.
Tensor checkpoint_backward(Commander& model, const Sequence& seq, const Tensor& target, double divisor,
                           Precision precision = Precision::FP32, double loss_temperature = 1.0) {
    auto rng = at::globalContext().defaultGenerator(seq.x.device());
    std::vector<Tensor> inputs, rng_states;
    Tensor features;
    {
        torch::NoGradGuard guard;
        Autocast autocast(precision, false);
        rng_states.push_back(rng.get_state());
        features = model->see(seq.x);
        for (auto& block : model->blocks) {
            inputs.push_back(features);
            rng_states.push_back(rng.get_state());
            features = block(features, seq.mask, seq.low, seq.high);
        }
    }
    features.requires_grad_(true);
    Tensor scores;
    {
        Autocast autocast(precision, false);
        scores = model->decode(features);
    }
    const auto loss = classification_loss(scores, target, loss_temperature);
    (loss / divisor).backward();
    auto downstream = features.grad();
    const auto rng_end = rng.get_state();
    for (size_t i = model->blocks.size(); i-- > 0;) {
        rng.set_state(rng_states[i + 1]);
        auto input = inputs[i].requires_grad_(true);
        Tensor output;
        {
            Autocast autocast(precision, false);
            output = model->blocks[i](input, seq.mask, seq.low, seq.high, false);
        }
        output.backward(downstream);
        downstream = input.grad();
    }
    rng.set_state(rng_states[0]);
    Tensor output;
    {
        Autocast autocast(precision, false);
        output = model->see(seq.x, false);
    }
    output.backward(downstream);
    rng.set_state(rng_end);
    return torch::stack({loss.detach().to(torch::kFloat64) * target.numel(),
                         scores.detach().argmax(-1).eq(target).sum().to(torch::kFloat64)});
}

void sync(const torch::Device& device) {
    if (device.is_cuda()) torch::cuda::synchronize(device.index());
}

struct Config {
    std::string train, test, output, checkpoint;
    Shape shape = kMatched;
    Mode mode = Mode::Full;
    torch::Device device{torch::kCUDA, 0};
    size_t batch = 1, accumulation = 1, epochs = 1, benchmark_samples = 512, warmup = 32;
    size_t train_limit = 0, validation_limit = 0, progress = 0, smoke_steps = 1, smoke_warmup = 2;
    uint64_t seed = 1;
    double lr = 0.001, clip_grad = 0;
    double lr_scr_wide_scale = 1.0;
    double loss_temperature = 1.0;
    float training_alpha = kAuthorSurrogateAlpha;
    Precision precision = Precision::FP32;
    bool self_test = false, smoke_train = false, cuda_graph = false, benchmark_only = false, validation_only = false;
    bool clip_grad_per_stage = false;
};

void usage() {
    std::cout
        << "spikcommander --mode full|readout|random|benchmark\n"
        << "  --shape matched|wide|shallow|shallow2|shallow1|ratio1|canonical\n"
        << "  --train SHDBIN --test SHDBIN --out DIR [--checkpoint FILE] [--device cuda:0|cpu]\n"
        << "  [--epochs 1] [--batch 1] [--accumulation 1] [--seed 1] [--lr .001] [--lr-scr-wide-scale 1.0]\n"
        << "  [--precision fp32|tf32|bf16|fp16] (fp16 for inference; use bf16 for mixed training)\n"
        << "  [--train-limit N] [--validation-limit N] [--progress N] [--clip-grad MAX_L2] [--clip-grad-per-stage]\n"
        << "  [--surrogate-alpha 5.0] [--loss-temperature 1.0] [--validation-only]\n"
        << "  benchmark: --test SHDBIN --checkpoint FILE [--benchmark-samples 512] [--benchmark-warmup 32]\n"
        << "             [--cuda-graph] [--benchmark-only]\n"
        << "  smoke test: --self-test [--device cpu|cuda:0]\n"
        << "  training pilot: --smoke-train --train SHDBIN [--precision bf16] [--smoke-steps 1] [--smoke-warmup 2]\n";
}

Config parse(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--self-test") {
            cfg.self_test = true;
            continue;
        }
        if (key == "--smoke-train") {
            cfg.smoke_train = true;
            continue;
        }
        if (key == "--tf32") {
            cfg.precision = Precision::TF32;
            continue;
        }
        if (key == "--cuda-graph") {
            cfg.cuda_graph = true;
            continue;
        }
        if (key == "--benchmark-only") {
            cfg.benchmark_only = true;
            continue;
        }
        if (key == "--validation-only") {
            cfg.validation_only = true;
            continue;
        }
        if (key == "--clip-grad-per-stage") {
            cfg.clip_grad_per_stage = true;
            continue;
        }
        if (++i == argc) throw std::runtime_error("missing value for " + key);
        const std::string value = argv[i];
        if (key == "--mode") {
            if (value == "full") cfg.mode = Mode::Full;
            else if (value == "readout") cfg.mode = Mode::Readout;
            else if (value == "random") cfg.mode = Mode::Random;
            else if (value == "benchmark") cfg.mode = Mode::Benchmark;
            else throw std::runtime_error("unknown mode: " + value);
        } else if (key == "--shape") {
            if (value == "matched") cfg.shape = kMatched;
            else if (value == "wide") cfg.shape = kWide;
            else if (value == "shallow") cfg.shape = kShallow;
            else if (value == "shallow2") cfg.shape = kShallow2;
            else if (value == "shallow1") cfg.shape = kShallow1;
            else if (value == "ratio1") cfg.shape = kRatioOne;
            else if (value == "canonical") cfg.shape = kCanonical;
            else throw std::runtime_error("unknown shape: " + value);
        } else if (key == "--train") cfg.train = value;
        else if (key == "--test") cfg.test = value;
        else if (key == "--out") cfg.output = value;
        else if (key == "--checkpoint") cfg.checkpoint = value;
        else if (key == "--device") cfg.device = torch::Device(value);
        else if (key == "--batch") cfg.batch = std::stoull(value);
        else if (key == "--accumulation") cfg.accumulation = std::stoull(value);
        else if (key == "--epochs") cfg.epochs = std::stoull(value);
        else if (key == "--seed") cfg.seed = std::stoull(value);
        else if (key == "--lr") cfg.lr = std::stod(value);
        else if (key == "--lr-scr-wide-scale") cfg.lr_scr_wide_scale = std::stod(value);
        else if (key == "--clip-grad") cfg.clip_grad = std::stod(value);
        else if (key == "--loss-temperature") cfg.loss_temperature = std::stod(value);
        else if (key == "--surrogate-alpha") cfg.training_alpha = std::stof(value);
        else if (key == "--smoke-steps") cfg.smoke_steps = std::stoull(value);
        else if (key == "--smoke-warmup") cfg.smoke_warmup = std::stoull(value);
        else if (key == "--precision") {
            if (value == "fp32") cfg.precision = Precision::FP32;
            else if (value == "tf32") cfg.precision = Precision::TF32;
            else if (value == "bf16") cfg.precision = Precision::BF16;
            else if (value == "fp16") cfg.precision = Precision::FP16;
            else throw std::runtime_error("unknown precision: " + value);
        }
        else if (key == "--benchmark-samples") cfg.benchmark_samples = std::stoull(value);
        else if (key == "--benchmark-warmup") cfg.warmup = std::stoull(value);
        else if (key == "--train-limit") cfg.train_limit = std::stoull(value);
        else if (key == "--validation-limit") cfg.validation_limit = std::stoull(value);
        else if (key == "--progress") cfg.progress = std::stoull(value);
        else throw std::runtime_error("unknown option: " + key);
    }
    if ((cfg.precision == Precision::BF16 || cfg.precision == Precision::FP16) && !cfg.device.is_cuda())
        throw std::runtime_error("16-bit autocast requires CUDA");
    if ((cfg.cuda_graph || cfg.benchmark_only) && (cfg.mode != Mode::Benchmark || cfg.smoke_train || cfg.self_test))
        throw std::runtime_error("CUDA Graph and benchmark-only options require benchmark mode");
    if (cfg.cuda_graph && !cfg.device.is_cuda()) throw std::runtime_error("CUDA Graph requires a CUDA device");
#ifndef SPIK_WITH_CUDA
    if (cfg.cuda_graph) throw std::runtime_error("CUDA Graph requires a CUDA build");
#endif
    if (!std::isfinite(cfg.training_alpha) || cfg.training_alpha <= 0)
        throw std::runtime_error("surrogate alpha must be positive and finite");
    if (!std::isfinite(cfg.loss_temperature) || cfg.loss_temperature <= 0)
        throw std::runtime_error("loss temperature must be positive and finite");
    if (cfg.validation_only && (cfg.mode == Mode::Benchmark || cfg.smoke_train || cfg.self_test))
        throw std::runtime_error("validation-only requires random, readout or full training mode");
    if (cfg.self_test) return cfg;
    if (!cfg.batch || !cfg.accumulation || !std::isfinite(cfg.lr) || cfg.lr <= 0 || cfg.batch > 65536 / cfg.accumulation
        || !std::isfinite(cfg.clip_grad) || cfg.clip_grad < 0) {
        throw std::runtime_error("invalid batch, accumulation, learning rate or gradient norm limit");
    }
    const double scr_wide_lr = cfg.lr * cfg.lr_scr_wide_scale;
    if (!std::isfinite(cfg.lr_scr_wide_scale) || cfg.lr_scr_wide_scale <= 0
        || !std::isfinite(scr_wide_lr) || scr_wide_lr <= 0) {
        throw std::runtime_error("SCR learning rate scale and resulting rate must be positive and finite");
    }
    if (cfg.lr_scr_wide_scale != 1.0 && cfg.mode != Mode::Full)
        throw std::runtime_error("--lr-scr-wide-scale requires full training");
    if (cfg.clip_grad_per_stage && (cfg.mode != Mode::Full || cfg.clip_grad <= 0))
        throw std::runtime_error("per-stage clipping needs full training and a positive --clip-grad");
    if (cfg.smoke_train) {
        if (cfg.train.empty() || cfg.shape.width == 1152 || cfg.precision == Precision::FP16 || !cfg.smoke_steps)
            throw std::runtime_error("smoke training needs --train, a trainable shape, positive steps and FP32/TF32/BF16");
        return cfg;
    }
    if (cfg.test.empty() && !cfg.validation_only) throw std::runtime_error("missing test file");
    if (cfg.mode == Mode::Benchmark) {
        if (cfg.checkpoint.empty() || cfg.batch != 1 || !cfg.warmup || !cfg.benchmark_samples)
            throw std::runtime_error("benchmark needs checkpoint, batch 1 and positive warmup and sample count");
    } else if (cfg.train.empty() || cfg.output.empty()) {
        throw std::runtime_error("training and random modes need --train and --out");
    } else if (cfg.mode == Mode::Full && cfg.shape.width == 1152 && cfg.epochs) {
        throw std::runtime_error("shape ratio1 requires >8 GiB for the resident FP32 AdamW implementation");
    } else if ((cfg.mode == Mode::Full || cfg.mode == Mode::Readout) && cfg.epochs && cfg.precision == Precision::FP16) {
        throw std::runtime_error("mixed training uses BF16 to preserve exponent range");
    }
    return cfg;
}

torch::optim::AdamW make_optimizer(const Commander& model, const Config& cfg, Mode mode) {
    auto options = torch::optim::AdamWOptions(cfg.lr).weight_decay(0.01);
    if (mode == Mode::Readout) return torch::optim::AdamW(model->head->parameters(), options);
    if (cfg.lr_scr_wide_scale == 1.0) return torch::optim::AdamW(model->parameters(), options);

    const auto named = model->named_parameters();
    std::vector<Tensor> ordinary, wide;
    std::unordered_set<const void*> assigned;
    for (const auto& item : named) {
        const auto& name = item.key();
        const auto& param = item.value();
        TORCH_CHECK(assigned.insert(param.unsafeGetTensorImpl()).second, "duplicate AdamW parameter ", name);
        const bool is_wide = name.find(".scr.expand.") != std::string::npos
            || name.find(".scr.contract.") != std::string::npos
            || name.find(".scr.dw.") != std::string::npos
            || name.find(".scr.bna.") != std::string::npos
            || name.find(".scr.bnd.") != std::string::npos;
        (is_wide ? wide : ordinary).push_back(param);
    }
    // SCR contributes five weights and two normalization biases per block.
    TORCH_CHECK(!ordinary.empty() && wide.size() == 7 * model->blocks.size()
                    && ordinary.size() + wide.size() == model->parameters().size(),
                "incomplete AdamW parameter partition for SCR");
    auto scaled = std::make_unique<torch::optim::AdamWOptions>(options);
    scaled->lr(cfg.lr * cfg.lr_scr_wide_scale);
    std::vector<torch::optim::OptimizerParamGroup> groups;
    groups.emplace_back(std::move(ordinary));
    groups.emplace_back(std::move(wide), std::move(scaled));
    return torch::optim::AdamW(groups, options);
}

struct Metric {
    size_t samples;
    double loss, accuracy, seconds;
    size_t clipped_steps = 0;
    double max_raw_grad_l2 = 0, max_applied_grad_l2 = 0;
};

struct Clipping {
    double norm, scale;
};

std::vector<Tensor> gradients(const std::vector<Tensor>& parameters) {
    std::vector<Tensor> grads;
    grads.reserve(parameters.size());
    for (const auto& p : parameters) {
        if (p.grad().defined()) grads.push_back(p.grad());
    }
    TORCH_CHECK(!grads.empty(), "optimizer received no gradients");
    return grads;
}

Tensor gradient_norm(const std::vector<Tensor>& grads) {
    // Squaring a finite FP32 gradient can overflow in FP32 before AdamW sees it.
    // Accumulate the per-parameter and global sums of squares in FP64.
    const auto norms = at::_foreach_norm(grads, 2, at::kDouble);
    return torch::stack(norms).norm();
}

Clipping clip_gradient(const std::vector<Tensor>& parameters, double limit) {
    torch::NoGradGuard guard;
    const auto grads = gradients(parameters);
    const double norm = gradient_norm(grads).item<double>();
    TORCH_CHECK(std::isfinite(norm), "non-finite global gradient norm before AdamW");
    const double scale = norm > limit ? limit / norm : 1;
    if (scale < 1) at::_foreach_mul_(grads, scale);
    return {norm, scale};
}

struct GradientNorms {
    double raw = 0, applied = 0;
    bool clipped = false;
};

std::vector<std::vector<Tensor>> stage_parameters(const Commander& model) {
    std::vector<std::vector<Tensor>> groups;
    groups.reserve(model->blocks.size() + 2);
    groups.push_back(model->see->parameters());
    for (const auto& block : model->blocks) groups.push_back(block->parameters());
    groups.push_back(model->head->parameters());
    return groups;
}

GradientNorms clip_gradient_by_stage(const std::vector<std::vector<Tensor>>& parameters, double limit) {
    torch::NoGradGuard guard;
    std::vector<std::vector<Tensor>> stage_grads;
    std::vector<Tensor> stage_norms;
    stage_grads.reserve(parameters.size());
    stage_norms.reserve(parameters.size());
    for (const auto& group : parameters) {
        stage_grads.push_back(gradients(group));
        stage_norms.push_back(gradient_norm(stage_grads.back()));
    }
    const auto norms = torch::stack(stage_norms).to(torch::kCPU);
    const auto values = norms.const_data_ptr<double>();
    for (size_t i = 0; i < parameters.size(); ++i)
        TORCH_CHECK(std::isfinite(values[i]), "non-finite gradient norm in optimizer stage ", i, " before AdamW");
    const double stage_limit = limit / std::sqrt(double(parameters.size()));
    GradientNorms report;
    for (size_t i = 0; i < parameters.size(); ++i) {
        const auto norm = values[i];
        const auto scale = norm > stage_limit ? stage_limit / norm : 1.0;
        if (scale < 1) {
            at::_foreach_mul_(stage_grads[i], scale);
            report.clipped = true;
        }
        report.raw = std::hypot(report.raw, norm);
        report.applied = std::hypot(report.applied, scale * norm);
    }
    return report;
}

Tensor rows_to_device(const std::vector<int64_t>& rows, size_t begin, size_t end, const torch::Device& device) {
    return torch::from_blob(const_cast<int64_t*>(rows.data() + begin), {static_cast<int64_t>(end - begin)},
                            torch::kInt64).to(device);
}

Metric run_split(Commander& model, const Dataset& data, const std::vector<int64_t>& rows, const Config& cfg,
                 Mode mode, torch::optim::AdamW* optimizer, const Tensor& cache = {}) {
    if (rows.empty()) throw std::runtime_error("cannot score an empty split");
    Autocast autocast(optimizer == nullptr ? cfg.precision : Precision::FP32, true);
    const auto options = data.targets.options().dtype(torch::kFloat64);
    auto stats = torch::zeros({2}, options);
    const auto group = cfg.batch * cfg.accumulation;
    const bool clipping_enabled = cfg.clip_grad > 0 && optimizer;
    const auto optimization_stages = clipping_enabled && cfg.clip_grad_per_stage ? stage_parameters(model)
        : std::vector<std::vector<Tensor>>();
    const auto optimization_parameters = clipping_enabled && optimization_stages.empty()
        ? (mode == Mode::Full ? model->parameters() : model->head->parameters()) : std::vector<Tensor>();
    Metric metric{rows.size(), 0, 0, 0};
    sync(cfg.device);
    const auto start = std::chrono::steady_clock::now();
    for (size_t offset = 0, step = 0; offset < rows.size(); offset += cfg.batch, ++step) {
        const size_t end = std::min(rows.size(), offset + cfg.batch);
        const size_t group_start = offset / group * group;
        const size_t group_end = std::min(rows.size(), group_start + group);
        if (optimizer && offset == group_start) optimizer->zero_grad();
        const auto indices = rows_to_device(rows, offset, end, cfg.device);
        const auto targets = data.targets.index_select(0, indices);
        if (mode == Mode::Full && optimizer) {
            const auto seq = make_sequence(data.frames.index_select(0, indices).to(torch::kFloat32));
            stats.add_(checkpoint_backward(model, seq, targets, double(group_end - group_start) / (end - offset),
                                            cfg.precision, cfg.loss_temperature));
        } else {
            Tensor features;
            {
                torch::NoGradGuard guard;
                if (cache.defined()) {
                    features = cache.index_select(0, indices).transpose(0, 1);
                } else {
                    const auto seq = make_sequence(data.frames.index_select(0, indices).to(torch::kFloat32));
                    features = model->encode(seq.x, seq.mask, seq.low, seq.high);
                }
            }
            torch::AutoGradMode guard(optimizer != nullptr);
            const auto scores = model->decode(features);
            const auto loss = classification_loss(scores, targets, cfg.loss_temperature);
            if (optimizer) (loss * (double(end - offset) / (group_end - group_start))).backward();
            stats.add_(torch::stack({loss.detach().to(torch::kFloat64) * (end - offset),
                                     scores.detach().argmax(-1).eq(targets).sum().to(torch::kFloat64)}));
        }
        if (optimizer && end == group_end) {
            if (clipping_enabled) {
                GradientNorms clipping;
                if (optimization_stages.empty()) {
                    const auto global = clip_gradient(optimization_parameters, cfg.clip_grad);
                    clipping = {global.norm, global.norm * global.scale, global.scale < 1};
                } else {
                    clipping = clip_gradient_by_stage(optimization_stages, cfg.clip_grad);
                }
                metric.clipped_steps += clipping.clipped;
                metric.max_raw_grad_l2 = std::max(metric.max_raw_grad_l2, clipping.raw);
                metric.max_applied_grad_l2 = std::max(metric.max_applied_grad_l2, clipping.applied);
            }
            optimizer->step();
        }
        if (cfg.progress && optimizer && (step + 1) % cfg.progress == 0) {
            sync(cfg.device);
            std::cerr << "training_examples=" << end << '/' << rows.size()
                      << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                      << " clipped_steps=" << metric.clipped_steps << " max_raw_grad_l2=" << metric.max_raw_grad_l2
                      << " max_applied_grad_l2=" << metric.max_applied_grad_l2
                      << '\n';
        }
    }
    const auto result = stats.to(torch::kCPU);
    sync(cfg.device);
    metric.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    metric.loss = result[0].item<double>() / rows.size();
    metric.accuracy = result[1].item<double>() / rows.size();
    return metric;
}

Tensor cache_features(Commander& model, const Dataset& data, const std::vector<int64_t>& rows, const Config& cfg) {
    torch::NoGradGuard guard;
    Autocast autocast(cfg.precision, true);
    model->eval();
    auto cache = torch::zeros({data.frames.size(0), kTicks, cfg.shape.width},
                              data.frames.options().dtype(torch::kFloat32));
    const auto start = std::chrono::steady_clock::now();
    for (size_t offset = 0, step = 0; offset < rows.size(); offset += cfg.batch, ++step) {
        const auto end = std::min(offset + cfg.batch, rows.size());
        const auto indices = rows_to_device(rows, offset, end, cfg.device);
        const auto seq = make_sequence(data.frames.index_select(0, indices).to(torch::kFloat32));
        cache.index_copy_(0, indices, model->encode(seq.x, seq.mask, seq.low, seq.high).transpose(0, 1));
        if (cfg.progress && (step + 1) % cfg.progress == 0) {
            sync(cfg.device);
            std::cerr << "cached_examples=" << end << '/' << rows.size()
                      << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                      << '\n';
        }
    }
    sync(cfg.device);
    return cache;
}

std::vector<int64_t> all_rows(const Dataset& data) {
    std::vector<int64_t> rows(data.host_targets.size());
    std::iota(rows.begin(), rows.end(), 0);
    return rows;
}

constexpr const char* kMetricColumns = "phase,epoch,samples,loss,accuracy,seconds,samples_per_second,tick_updates,"
    "once_per_clip_updates,clipped_steps,max_raw_grad_l2,max_applied_grad_l2\n";

void report(std::ostream& out, const char* phase, size_t epoch, const Metric& m, Shape shape,
            bool cached = false) {
    const auto per_sample = shape.per_tick() * kTicks;
    const auto updates = m.samples * per_sample;
    out << phase << ',' << epoch << ',' << m.samples << ',' << m.loss << ',' << m.accuracy << ','
        << m.seconds << ',' << m.samples / m.seconds << ',' << (cached ? 0 : updates) << ','
        << (cached ? 0 : m.samples * shape.per_clip()) << ',' << m.clipped_steps << ',' << m.max_raw_grad_l2
        << ',' << m.max_applied_grad_l2 << '\n';
}

size_t parameter_count(const Commander& model) {
    size_t total = 0;
    for (const auto& p : model->parameters()) total += p.numel();
    return total;
}

void save(const Commander& model, const std::string& file) {
    torch::serialize::OutputArchive archive;
    model->save(archive);
    archive.save_to(file + ".tmp");
    std::filesystem::rename(file + ".tmp", file);
}

void restore(Commander& model, const std::string& file, const torch::Device& device) {
    torch::serialize::InputArchive archive;
    archive.load_from(file, device);
    model->load(archive);
}

double percentile(const std::vector<double>& sorted, double fraction) {
    const auto position = fraction * (sorted.size() - 1);
    const auto lower = static_cast<size_t>(std::floor(position));
    const auto upper = static_cast<size_t>(std::ceil(position));
    return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

#ifdef SPIK_WITH_CUDA
struct InferenceOutput {
    Tensor logits, scores;
};

InferenceOutput infer_logits(Commander& model, const Tensor& frames) {
    const auto seq = make_sequence(frames.to(torch::kFloat32));
    const auto features = model->encode(seq.x, seq.mask, seq.low, seq.high);
    auto logits = model->class_logits(features);
    auto scores = logits.softmax(-1).sum(0);
    return {logits, scores};
}

class CapturedInference {
public:
    CapturedInference(Commander& model, const Tensor& first)
        : stream(c10::cuda::getStreamFromPool(false, first.get_device())) {
        TORCH_CHECK(!model->is_training() && first.size(0) == 1, "CUDA Graph needs a batch-one model in eval mode");
        torch::NoGradGuard no_grad;
        sync(first.device());
        const c10::cuda::CUDAStreamGuard guard(stream);
        input = first.clone();
        // Warm up cuBLAS/cuDNN and materialize the frozen autocast weights on the capture stream.
        for (int i = 0; i < 3; ++i) infer_logits(model, input);
        stream.synchronize();
        graph.capture_begin();
        output = infer_logits(model, input);
        graph.capture_end();
    }

    void verify(Commander& model, const Dataset& data, const std::vector<int64_t>& rows, size_t count) {
        torch::NoGradGuard no_grad;
        const c10::cuda::CUDAStreamGuard guard(stream);
        double max_logits = 0, max_scores = 0;
        size_t exact = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto frames = data.frames.narrow(0, rows[i], 1);
            const auto eager = infer_logits(model, frames);
            replay(frames);
            max_logits = std::max(max_logits, (eager.logits - output.logits).abs().max().item<double>());
            max_scores = std::max(max_scores, (eager.scores - output.scores).abs().max().item<double>());
            exact += eager.logits.equal(output.logits) && eager.scores.equal(output.scores);
            TORCH_CHECK(torch::allclose(eager.logits, output.logits, 1e-5, 1e-5)
                            && torch::allclose(eager.scores, output.scores, 1e-5, 1e-5)
                            && eager.scores.argmax(-1).equal(output.scores.argmax(-1)),
                        "CUDA Graph differs from eager for row ", rows[i], " (logit max abs ", max_logits,
                        ", score max abs ", max_scores, ")");
        }
        std::cout << "graph_parity_clips=" << count << " bitwise_equal_clips=" << exact
                  << " max_abs_logit_delta=" << max_logits << " max_abs_score_delta=" << max_scores << '\n';
    }

    Metric score(const Dataset& data, const std::vector<int64_t>& rows, double loss_temperature) {
        torch::NoGradGuard no_grad;
        const c10::cuda::CUDAStreamGuard guard(stream);
        auto stats = torch::zeros({2}, data.targets.options().dtype(torch::kFloat64));
        stream.synchronize();
        const auto start = std::chrono::steady_clock::now();
        for (const auto row : rows) {
            const auto target = data.targets.narrow(0, row, 1);
            replay(data.frames.narrow(0, row, 1));
            const auto loss = classification_loss(output.scores, target, loss_temperature);
            stats.add_(torch::stack({loss.to(torch::kFloat64),
                                     output.scores.argmax(-1).eq(target).sum().to(torch::kFloat64)}));
        }
        const auto result = stats.to(torch::kCPU);
        stream.synchronize();
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return {rows.size(), result[0].item<double>() / rows.size(), result[1].item<double>() / rows.size(), seconds};
    }

private:
    void replay(const Tensor& frames) {
        input.copy_(frames, true);
        graph.replay();
    }

    c10::cuda::CUDAStream stream;
    at::cuda::CUDAGraph graph;
    Tensor input;
    InferenceOutput output;
};
#endif

void benchmark(Commander& model, const Dataset& test, const Config& cfg) {
    model->eval();
    Autocast autocast(cfg.precision, true);
    auto rows = all_rows(test);
    uint64_t seed = UINT64_C(0x5348445f494e4645);
    shuffle(rows, seed);
    const std::vector<int64_t> warm(rows.begin(), rows.begin() + std::min(rows.size(), cfg.warmup));
    std::function<Metric(const std::vector<int64_t>&)> score = [&](const std::vector<int64_t>& indices) {
        return run_split(model, test, indices, cfg, Mode::Benchmark, nullptr);
    };
#ifdef SPIK_WITH_CUDA
    std::unique_ptr<CapturedInference> graph;
    if (cfg.cuda_graph) {
        const auto start = std::chrono::steady_clock::now();
        graph = std::make_unique<CapturedInference>(model, test.frames.narrow(0, rows.front(), 1));
        std::cout << "graph_capture_setup_seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << '\n';
        graph->verify(model, test, rows, std::min({rows.size(), cfg.benchmark_samples, size_t(8)}));
        score = [&](const std::vector<int64_t>& indices) { return graph->score(test, indices, cfg.loss_temperature); };
    }
#endif
    score(warm);
    rows.resize(std::min(rows.size(), cfg.benchmark_samples));
    std::vector<double> wall_ms;
    wall_ms.reserve(rows.size());
    std::vector<int64_t> request(1);
    for (size_t i = 0; i < rows.size(); ++i) {
        request.front() = rows[i];
        const auto start = std::chrono::steady_clock::now();
        score(request);
        wall_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        if (cfg.progress && (i + 1) % cfg.progress == 0) {
            std::cerr << "latency_examples=" << i + 1 << '/' << rows.size() << '\n';
        }
    }
    const auto metric = score(rows);
    const auto mean = std::accumulate(wall_ms.begin(), wall_ms.end(), 0.0) / wall_ms.size();
    auto sorted = wall_ms;
    std::sort(sorted.begin(), sorted.end());
    const auto examples_per_second = static_cast<double>(rows.size()) / metric.seconds;
    const auto tick_updates = cfg.shape.per_tick() * kTicks;
    const auto gate_updates = cfg.shape.per_clip();
    const auto columns = "model,backend,precision,seed,samples,warmup,batch,neurons,ticks,accuracy,loss,wall_ms_mean,"
        "wall_ms_p50,wall_ms_p95,end_to_end_seconds,examples_per_second,tick_updates_per_example,"
        "once_per_clip_updates_per_example,end_to_end_neuron_updates_per_second";
    const auto update_report = [&](std::ostream& out) {
        out << std::setprecision(10) << columns << '\n' << "spikcommander,"
            << (cfg.cuda_graph ? "cuda_graph," : "eager,") << precision_name(cfg.precision)
            << ',' << cfg.seed << ',' << rows.size() << ',' << warm.size() << ",1,"
            << cfg.shape.per_tick() + cfg.shape.per_clip() << ',' << kTicks << ',' << metric.accuracy << ','
            << metric.loss << ',' << mean << ',' << percentile(sorted, 0.50) << ',' << percentile(sorted, 0.95)
            << ',' << metric.seconds << ',' << examples_per_second << ',' << tick_updates << ',' << gate_updates
            << ',' << examples_per_second * (tick_updates + gate_updates) << '\n';
    };
    update_report(std::cout);
    if (!cfg.output.empty()) {
        const std::filesystem::path out(cfg.output);
        std::filesystem::create_directories(out);
        const auto aggregate_file = out / "benchmark.csv";
        const auto examples_file = out / "benchmark_examples.csv";
        if (std::filesystem::exists(aggregate_file) || std::filesystem::exists(examples_file))
            throw std::runtime_error("benchmark output exists");
        std::ofstream aggregate(aggregate_file), examples(examples_file);
        if (!aggregate || !examples) throw std::runtime_error("cannot create benchmark output");
        update_report(aggregate);
        examples << std::setprecision(10) << "test_index,wall_ms\n";
        for (size_t i = 0; i < rows.size(); ++i) examples << rows[i] << ',' << wall_ms[i] << '\n';
    }
    if (!cfg.benchmark_only) {
        std::cout << kMetricColumns;
        report(std::cout, "test", 0, score(all_rows(test)), cfg.shape);
    }
}

void train(Commander& model, const Config& cfg) {
    const auto data = Dataset::load(cfg.train, cfg.device);
    auto [training, validation] = split_train(data);
    auto epoch_seed = cfg.seed;
    if (cfg.train_limit && training.size() > cfg.train_limit) {
        shuffle(training, epoch_seed);
        training.resize(cfg.train_limit);
    }
    if (cfg.validation_limit && validation.size() > cfg.validation_limit) {
        uint64_t validation_pilot_seed = UINT64_C(0x5348445f56414c50);
        shuffle(validation, validation_pilot_seed);
        validation.resize(cfg.validation_limit);
    }
    std::filesystem::create_directories(cfg.output);
    const auto file = (std::filesystem::path(cfg.output) / "best.pt").string();
    const auto csv = (std::filesystem::path(cfg.output) / "epochs.csv").string();
    if (std::filesystem::exists(csv) || std::filesystem::exists(file)) throw std::runtime_error("output exists");
    std::ofstream log(csv);
    if (!log) throw std::runtime_error("cannot open epoch log: " + csv);
    log << kMetricColumns;
    std::cout << kMetricColumns;
    Tensor cached;
    if (cfg.mode == Mode::Readout && cfg.epochs) {
        std::vector<int64_t> cache_rows = training;
        cache_rows.insert(cache_rows.end(), validation.begin(), validation.end());
        const auto start = std::chrono::steady_clock::now();
        cached = cache_features(model, data, cache_rows, cfg);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "readout_feature_cache_seconds=" << elapsed << " clips=" << cache_rows.size() << '\n';
    }
    auto optimizer = make_optimizer(model, cfg, cfg.mode);
    model->eval();
    auto best = run_split(model, data, validation, cfg, Mode::Random, nullptr, cached);
    size_t best_epoch = 0;
    report(log, "validation", 0, best, cfg.shape, cached.defined());
    report(std::cout, "validation", 0, best, cfg.shape, cached.defined());
    if (!cfg.validation_only && (cfg.mode == Mode::Random || cfg.epochs == 0)) save(model, file);
    for (size_t epoch = 1; cfg.mode != Mode::Random && epoch <= cfg.epochs; ++epoch) {
        shuffle(training, epoch_seed);
        model->train(cfg.mode == Mode::Full);
        const auto result = run_split(model, data, training, cfg, cfg.mode, &optimizer, cached);
        report(log, "train", epoch, result, cfg.shape, cached.defined());
        report(std::cout, "train", epoch, result, cfg.shape, cached.defined());
        model->eval();
        const auto valid = run_split(model, data, validation, cfg, Mode::Random, nullptr, cached);
        report(log, "validation", epoch, valid, cfg.shape, cached.defined());
        report(std::cout, "validation", epoch, valid, cfg.shape, cached.defined());
        if (epoch == 1 || valid.accuracy > best.accuracy
            || (valid.accuracy == best.accuracy && valid.loss < best.loss)) {
            if (!cfg.validation_only) save(model, file);
            best = valid;
            best_epoch = epoch;
        }
        log.flush();
    }
    if (cfg.validation_only) {
        std::cout << "selected_epoch=" << best_epoch << " validation_accuracy=" << best.accuracy
                  << " validation_loss=" << best.loss << '\n';
        return;
    }
    restore(model, file, cfg.device);
    model->eval();
    const auto test = Dataset::load(cfg.test, cfg.device);
    const auto result = run_split(model, test, all_rows(test), cfg, Mode::Random, nullptr);
    report(log, "test", best_epoch, result, cfg.shape);
    report(std::cout, "test", best_epoch, result, cfg.shape);
    std::cout << "selected_epoch=" << best_epoch << " checkpoint=" << file << '\n';
}

void self_test(const torch::Device& device) {
    torch::manual_seed(312);
    TORCH_CHECK(kMatched.per_tick() == 984192 && kMatched.per_clip() == 75648);
    TORCH_CHECK(kMatched.per_tick() + kMatched.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kWide.per_tick() == 1053888 && kWide.per_clip() == 5952);
    TORCH_CHECK(kWide.per_tick() + kWide.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kShallow.per_tick() == 1058304 && kShallow.per_clip() == 1536);
    TORCH_CHECK(kShallow.per_tick() + kShallow.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kShallow.parameters() == 281504448);
    TORCH_CHECK(kShallow2.per_tick() == 1059648 && kShallow2.per_clip() == 192);
    TORCH_CHECK(kShallow2.per_tick() + kShallow2.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kShallow2.parameters() == 148539088);
    TORCH_CHECK(kShallow1.per_tick() == 1059744 && kShallow1.per_clip() == 96);
    TORCH_CHECK(kShallow1.per_tick() + kShallow1.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kShallow1.parameters() == 148634376);
    TORCH_CHECK(kRatioOne.per_tick() + kRatioOne.per_clip() == kMatchedNeurons);
    TORCH_CHECK(kCanonical.per_tick() == 1856 && kCanonical.per_clip() == 128);
    const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto extreme = torch::zeros({2}, options).requires_grad_(true);
    extreme.mutable_grad() = torch::tensor({3e30f, 4e30f}, options);
    const auto grad_clip = clip_gradient({extreme}, 2.0);
    TORCH_CHECK(std::abs(grad_clip.norm / 5e30 - 1) < 2e-6
        && torch::allclose(extreme.grad(), torch::tensor({1.2f, 1.6f}, options), 1e-6, 1e-6),
        "gradient clipping must remain finite when the FP32 sum of squares would overflow");
    auto small = torch::zeros({2}, options).requires_grad_(true);
    const auto small_grad = torch::tensor({0.3f, 0.4f}, options);
    small.mutable_grad() = small_grad.clone();
    extreme.mutable_grad() = torch::tensor({3e30f, 4e30f}, options);
    const auto staged = clip_gradient_by_stage({{extreme}, {small}}, std::sqrt(2.0));
    TORCH_CHECK(staged.clipped && std::abs(staged.raw / 5e30 - 1) < 2e-6
        && std::abs(staged.applied - std::sqrt(1.25)) < 2e-6
        && torch::allclose(extreme.grad(), torch::tensor({0.6f, 0.8f}, options), 1e-6, 1e-6)
        && small.grad().equal(small_grad), "stage clipping must preserve independent small gradients");
    // Hand-computed voltage crosses threshold on tick 1, hard resets, then
    // advances below threshold. Detached reset blocks future voltage gradients.
    for (const auto alpha : {kAuthorSurrogateAlpha, 2.0f}) {
        auto input = torch::tensor({0.30f, 0.40f, 0.25f}, options).reshape({3, 1}).set_requires_grad(true);
        const auto actual = lif(input, alpha);
        const auto expected = torch::tensor({0.0f, 1.0f, 0.0f}, options).reshape_as(actual);
        TORCH_CHECK(actual.equal(expected), "LIF forward differs from hand computation at alpha=", alpha);
        actual.sum().backward();
        const auto slope = [alpha](float voltage) {
            const double a = 1.5707963267948966 * alpha * (voltage - 1.0f);
            return static_cast<float>(0.5 * alpha / (1 + a * a));
        };
        const auto expected_grad = torch::tensor({slope(.8f) + .5f * slope(1.05f), slope(1.05f), slope(.75f)}, options)
                                       .reshape_as(input);
        TORCH_CHECK(torch::allclose(input.grad(), expected_grad, 3e-6, 3e-6),
                    "LIF gradient differs from formula at alpha=", alpha);
    }

    auto model = Commander(kCanonical);
    model->to(device);
    TORCH_CHECK(parameter_count(model) == size_t(kCanonical.parameters()), "canonical parameter count");
    Config optimizer_cfg;
    auto ordinary_optimizer = make_optimizer(model, optimizer_cfg, Mode::Full);
    TORCH_CHECK(ordinary_optimizer.param_groups().size() == 1, "unscaled AdamW needs one parameter group");
    optimizer_cfg.lr_scr_wide_scale = 0.1;
    auto scaled_optimizer = make_optimizer(model, optimizer_cfg, Mode::Full);
    const auto& groups = scaled_optimizer.param_groups();
    TORCH_CHECK(groups.size() == 2 && groups[1].params().size() == 7
                    && groups[0].options().get_lr() == optimizer_cfg.lr
                    && groups[1].options().get_lr() == optimizer_cfg.lr * optimizer_cfg.lr_scr_wide_scale,
                "SCR AdamW parameter groups or rates differ from configuration");
    auto x = torch::rand({2, kTicks, kFeatures}, options).gt(.75).to(torch::kFloat32);
    x.slice(1, 75, kTicks).zero_();
    auto seq = make_sequence(x);
    TORCH_CHECK(seq.mask.sum().item<int64_t>() == 150);
    const auto y = torch::tensor({2, 5}, options.dtype(torch::kInt64));
    auto rng = at::globalContext().defaultGenerator(device);
    const auto initial_state = rng.get_state();
    model->train();
    const auto features = model->encode(seq.x, seq.mask, seq.low, seq.high);
    TORCH_CHECK(features.sizes() == torch::IntArrayRef({kTicks, 2, kCanonical.width}));
    const auto scores = model->decode(features);
    TORCH_CHECK(torch::allclose(scores.sum(-1), torch::full({2}, kTicks, options), 1e-5, 1e-5));
    const auto loss = F::cross_entropy(scores, y);
    loss.backward();
    const auto params = model->parameters();
    std::vector<Tensor> direct;
    for (const auto& p : params) {
        TORCH_CHECK(p.grad().defined() && p.grad().isfinite().all().item<bool>());
        direct.push_back(p.grad().detach().clone());
    }
    const auto stats_before = model->see->bn1->num_batches_tracked.item<int64_t>();
    model->zero_grad();
    rng.set_state(initial_state);
    const auto check = checkpoint_backward(model, seq, y, 1);
    TORCH_CHECK(std::abs(check[0].item<double>() / 2 - loss.item<double>()) < 2e-5, "checkpoint forward parity");
    TORCH_CHECK(model->see->bn1->num_batches_tracked.item<int64_t>() == stats_before + 1,
                "checkpoint replay must not mutate BatchNorm buffers");
    for (size_t i = 0; i < params.size(); ++i) {
        TORCH_CHECK(torch::allclose(params[i].grad(), direct[i], 3e-5, 3e-5),
                    "checkpoint gradient differs from direct backward at weight ", i);
    }
    sync(device);
    std::cout << "self-test passed device=" << device << " tick_neurons=" << kCanonical.per_tick()
              << " per_clip_gate_neurons=" << kCanonical.per_clip() << " parameters=" << parameter_count(model) << '\n';
}

void smoke_train(Commander& model, const Config& cfg) {
    const auto data = Dataset::load(cfg.train, cfg.device);
    auto rows = split_train(data).first;
    auto seed = cfg.seed;
    shuffle(rows, seed);
    const auto group_size = cfg.batch * cfg.accumulation;
    if (cfg.smoke_steps > rows.size() / group_size)
        throw std::runtime_error("smoke steps exceed distinct full batches in the training split");
    const auto skip = std::min(cfg.smoke_warmup, cfg.smoke_steps - 1);
    auto optimizer = make_optimizer(model, cfg, Mode::Full);
    const auto first_parameter = model->see->embed->weight.detach().clone();
    model->train();
    std::cout << kMetricColumns;
    double warmed_seconds = 0;
    size_t warmed_samples = 0;
    for (size_t step = 0; step < cfg.smoke_steps; ++step) {
        const auto begin = rows.begin() + step * group_size;
        const std::vector<int64_t> batch(begin, begin + group_size);
        const auto metric = run_split(model, data, batch, cfg, Mode::Full, &optimizer);
        TORCH_CHECK(std::isfinite(metric.loss), "non-finite loss in smoke step ", step + 1);
        report(std::cout, "smoke_train", step + 1, metric, cfg.shape);
        if (step >= skip) {
            warmed_seconds += metric.seconds;
            warmed_samples += metric.samples;
        }
    }
    std::cout << "smoke_warmup_steps=" << skip << " measured_steps=" << cfg.smoke_steps - skip
              << " warmed_clips=" << warmed_samples << " warmed_seconds=" << warmed_seconds
              << " warmed_clips_per_second=" << warmed_samples / warmed_seconds << '\n';
    const auto executed = model->see->embed->weight.detach();
    const auto grad = model->see->embed->weight.grad();
    TORCH_CHECK(grad.defined() && grad.isfinite().all().item<bool>(), "SEE training gradient invalid");
    const auto grad_max = grad.abs().max().item<float>();
    TORCH_CHECK(executed.isfinite().all().item<bool>() && !executed.equal(first_parameter),
                "actual training step must yield finite loss and update an SEE parameter");
    std::cout << "see_embedding_gradient_max=" << grad_max << '\n';
#ifdef SPIK_WITH_CUDA
    if (cfg.device.is_cuda()) {
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(cfg.device.index());
        constexpr size_t aggregate = 0;
        std::cout << "peak_cuda_allocated_bytes=" << stats.allocated_bytes[aggregate].peak
                  << " peak_cuda_reserved_bytes=" << stats.reserved_bytes[aggregate].peak << '\n';
    }
#endif
}
}

int main(int argc, char** argv) {
    try {
        std::cout << std::unitbuf << std::setprecision(10);
        if (argc < 2 || (argc == 2 && std::string(argv[1]) == "--help")) {
            usage();
            return argc < 2;
        }
        const auto cfg = parse(argc, argv);
        surrogate_alpha = cfg.training_alpha;
        if (cfg.device.is_cpu()) torch::set_num_threads(1);
        if (cfg.device.is_cuda() && !torch::cuda::is_available()) throw std::runtime_error("CUDA device unavailable");
        at::globalContext().setAllowTF32CuBLAS(cfg.precision == Precision::TF32);
        at::globalContext().setAllowTF32CuDNN(cfg.precision == Precision::TF32);
        if (cfg.self_test) {
            Autocast autocast(cfg.precision, false);
            self_test(cfg.device);
            return 0;
        }
        torch::manual_seed(cfg.seed);
        auto model = Commander(cfg.shape);
        model->to(cfg.device);
        TORCH_CHECK(parameter_count(model) == size_t(cfg.shape.parameters()), "model parameter-count mismatch");
        if (!cfg.checkpoint.empty()) restore(model, cfg.checkpoint, cfg.device);
        std::cout << "width=" << cfg.shape.width << " hidden=" << cfg.shape.hidden << " depth=" << cfg.shape.depth
                  << " heads=" << kHeads << " tick_neurons=" << cfg.shape.per_tick()
                  << " per_clip_gate_neurons=" << cfg.shape.per_clip()
                  << " total_neurons=" << cfg.shape.per_tick() + cfg.shape.per_clip()
                  << " parameters=" << parameter_count(model)
                  << " seed=" << cfg.seed << " batch=" << cfg.batch << " accumulation=" << cfg.accumulation
                  << " lr=" << cfg.lr << " lr_scr_wide_scale=" << cfg.lr_scr_wide_scale
                  << " precision=" << precision_name(cfg.precision) << " clip_grad=" << cfg.clip_grad
                  << " clip_grad_per_stage=" << cfg.clip_grad_per_stage
                  << " surrogate_alpha=" << cfg.training_alpha << " loss_temperature=" << cfg.loss_temperature
                  << " device=" << cfg.device << '\n';
        if (cfg.smoke_train) {
            smoke_train(model, cfg);
        } else if (cfg.mode == Mode::Benchmark) {
            const auto test = Dataset::load(cfg.test, cfg.device);
            benchmark(model, test, cfg);
        } else {
            train(model, cfg);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "spikcommander: " << error.what() << '\n';
        return 1;
    }
}
