// Exact, causal CPU baseline for the fixed 100-frame paired-port protocol.
// Build: c++ -O3 -march=native -std=c++17 explicit.cpp -o explicit
// Usage: ./explicit ports.txt test.u8 explicit-test.csv
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using Byte = std::uint8_t;
using Size = std::size_t;
using Clock = std::chrono::steady_clock;
constexpr Size Frames = 100;

// Never read beyond this frame, including the final partial machine word.
static inline Size first_active(const Byte* frame, Size width) {
    Size p = 0;
    for (; width - p >= sizeof(std::uint64_t); p += sizeof(std::uint64_t)) {
        std::uint64_t word;
        std::memcpy(&word, frame + p, sizeof(word));
        if (word) {
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            return p + __builtin_ctzll(word) / 8;
#else
            break;
#endif
        }
    }
    while (p < width && !frame[p]) ++p;
    return p;
}

template<class Index>
class Decoder {
    // Immutable after construction. Primary ports gather in address order.
    // Either query port maps to the same logical address.
    std::vector<Index> primary, address;
    std::vector<Byte> history;

    inline void remember(const Byte* frame) {
        Size i = 0;
        const Size k = primary.size();
        for (; k - i >= 8; i += 8) {
            unsigned packed = 0;
            for (unsigned bit = 0; bit < 8; ++bit)
                packed |= unsigned(frame[primary[i + bit]] == 1) << bit;
            history[i / 8] = Byte(packed);
        }
        if (i < k) {
            unsigned packed = 0;
            for (Size bit = 0; bit < k - i; ++bit)
                packed |= unsigned(frame[primary[i + bit]] == 1) << bit;
            history[i / 8] = Byte(packed);
        }
    }

public:
    Decoder(Size k, std::istream& ports)
        : primary(k), address(2 * k), history((k + 7) / 8) {
        std::vector<bool> seen(2 * k);
        for (Size i = 0; i < k; ++i) {
            Size a, b;
            if (!(ports >> a >> b) || a >= seen.size() || b >= seen.size()
                || a == b || seen[a] || seen[b])
                throw std::runtime_error("invalid port permutation");
            seen[a] = seen[b] = true;
            primary[i] = Index(a);
            address[a] = address[b] = Index(i);
        }
        ports >> std::ws;
        if (!ports.eof()) throw std::runtime_error("extra port data");
    }

    Size working_bytes() const { return history.size(); }
    Size lut_bytes() const { return (primary.size() + address.size()) * sizeof(Index); }

    int operator()(const Byte* record) {
        const Size width = address.size();
        // At least one address is written. The first active frame is
        // therefore 0 or 20. In the first half, 1 encodes one, 255 zero.
        // Each memory byte is overwritten, including unused padding bits.
        const Byte* frame = record;
        if (first_active(frame, width) == width) frame += 20 * width;
        remember(frame);
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : : "r"(history.data()) : "memory");
#endif

        // Repeated frames and the complementary second half carry no
        // further information under this protocol. Advance to tick 60.
        frame = record + 60 * width;
        const Size port = first_active(frame, width);
        if (port == width) throw std::runtime_error("missing query");
        const Size i = address[port];
        const int stored = (history[i / 8] >> (i % 8)) & 1;
        return stored ^ int(frame[port] == 1);
    }
};

struct Result {
    int pred;
    std::int64_t ns;
};

template<class Index>
void run(Size k, std::istream& ports, const char* input, const char* output) {
    Decoder<Index> decoder(k, ports);
    const Size stride = Frames * 2 * k;
    std::ifstream file(input, std::ios::binary | std::ios::ate);
    const std::streamoff length = file.tellg();
    if (length <= 0 || std::uintmax_t(length) > std::numeric_limits<Size>::max()
        || length > std::numeric_limits<std::streamsize>::max() || Size(length) % stride)
        throw std::runtime_error("invalid input size");
    // The benchmark harness owns the input and results. Neither is
    // decoder state. Complete disk I/O before timing any call.
    std::vector<Byte> ram(static_cast<Size>(length));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(ram.data()), length))
        throw std::runtime_error("input read failed");
    const Size n = ram.size() / stride;
    std::vector<Size> order(n);
    std::iota(order.begin(), order.end(), Size(0));
    std::mt19937 rng(1);  // Reproducible presentation order only.
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<Result> results(n);
    for (Size row : order) {
        const Byte* record = ram.data() + row * stride;
        const auto start = Clock::now();
        const int pred = decoder(record);
#if defined(__GNUC__) || defined(__clang__)
        // Make the class available before the closing clock read.
        asm volatile("" : : "r"(pred) : "memory");
#endif
        const auto end = Clock::now();
        results[row] = {pred, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   end - start).count()};
    }

    std::ofstream csv(output);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "row,pred,time_ns,score0,score1\n";
    for (Size row = 0; row < n; ++row) {
        const auto& r = results[row];
        // Signed class markers only. No probabilities or calibrated logits.
        csv << row << ',' << r.pred << ',' << r.ns
            << (r.pred ? ",-1,1\n" : ",1,-1\n");
    }
    csv.close();
    // Payload sizes exclude allocator/container metadata, transient scalar
    // registers, and the harness's input, permutation and result arrays.
    std::cout << "rows=" << n << " bits=" << k
              << " working_bytes=" << decoder.working_bytes()
              << " lut_bytes=" << decoder.lut_bytes()
              << " total_bytes=" << decoder.working_bytes() + decoder.lut_bytes()
              << '\n';
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: explicit ports.txt test.u8 explicit-test.csv");
        std::ifstream ports(argv[1]);
        Size k;
        if (!(ports >> k) || !k || k > std::numeric_limits<Size>::max() / (2 * Frames))
            throw std::runtime_error("invalid address count");
        const Size largest = 2 * k - 1;
        if (largest <= std::numeric_limits<std::uint8_t>::max())
            run<std::uint8_t>(k, ports, argv[2], argv[3]);
        else if (largest <= std::numeric_limits<std::uint16_t>::max())
            run<std::uint16_t>(k, ports, argv[2], argv[3]);
        else if (largest <= std::numeric_limits<std::uint32_t>::max())
            run<std::uint32_t>(k, ports, argv[2], argv[3]);
        else
            run<Size>(k, ports, argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
