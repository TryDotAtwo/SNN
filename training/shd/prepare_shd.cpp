#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::uint32_t ticks = 100;
constexpr std::uint32_t default_features = 70;
constexpr std::uint32_t fine_features = 140;
constexpr std::uint32_t classes = 20;
constexpr std::int32_t source_units = 700;
constexpr double duration = 1.4;
constexpr hsize_t read_batch = 64;

void check(bool valid, const std::string& message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

template <herr_t (*Close)(hid_t)>
class HdfHandle {
public:
    HdfHandle(hid_t id, const char* operation) : id_(id) {
        check(id_ >= 0, operation);
    }

    ~HdfHandle() { Close(id_); }
    HdfHandle(const HdfHandle&) = delete;
    HdfHandle& operator=(const HdfHandle&) = delete;

    operator hid_t() const { return id_; }

private:
    hid_t id_;
};

using File = HdfHandle<H5Fclose>;
using Dataset = HdfHandle<H5Dclose>;
using Space = HdfHandle<H5Sclose>;
using Type = HdfHandle<H5Tclose>;

void validate_dataset(hid_t dataset, hid_t space, hsize_t samples,
                      H5T_class_t element_type, bool variable_length, const char* path) {
    hsize_t extent = 0;
    check(H5Sget_simple_extent_ndims(space) == 1 &&
              H5Sget_simple_extent_dims(space, &extent, nullptr) == 1 && extent == samples,
          std::string(path) + ": unexpected one-dimensional split size");

    const Type type(H5Dget_type(dataset), "cannot access HDF5 dataset type");
    const auto type_class = H5Tget_class(type);
    if (variable_length) {
        check(type_class == H5T_VLEN, std::string(path) + ": expected variable-length records");
        const Type base(H5Tget_super(type), "cannot access HDF5 VLEN element type");
        check(H5Tget_class(base) == element_type, std::string(path) + ": unexpected element type");
    } else {
        check(type_class == element_type, std::string(path) + ": unexpected element type");
    }
}

class VlenBatch {
public:
    VlenBatch(hid_t dataset, hid_t file_space, hid_t memory_type, hid_t memory_space,
              hsize_t start, hsize_t count)
        : type_(memory_type), space_(memory_space), values_(count) {
        check(H5Sselect_hyperslab(file_space, H5S_SELECT_SET, &start, nullptr, &count, nullptr) >= 0,
              "cannot select HDF5 spike records");
        check(H5Dread(dataset, type_, space_, file_space, H5P_DEFAULT, values_.data()) >= 0,
              "cannot read HDF5 spike records");
    }

    ~VlenBatch() { H5Dvlen_reclaim(type_, space_, H5P_DEFAULT, values_.data()); }
    VlenBatch(const VlenBatch&) = delete;
    VlenBatch& operator=(const VlenBatch&) = delete;

    const hvl_t& operator[](std::size_t i) const { return values_[i]; }

private:
    hid_t type_;
    hid_t space_;
    std::vector<hvl_t> values_;
};

struct Stats {
    std::uint64_t total = 0;
    std::uint64_t outside = 0;
    std::uint64_t saturated = 0;
    std::uint64_t stored = 0;
    std::uint64_t occupied_bins = 0;
    std::uint32_t empty_samples = 0;
    unsigned max_bin_count = 0;
    double max_time = 0.0;
    std::array<std::uint32_t, classes> label_counts{};
};

void encode_sample(std::uint8_t* result, const hvl_t& times, const hvl_t& units,
                   std::size_t sample, std::uint32_t features, Stats& stats) {
    if (times.len != units.len) {
        throw std::runtime_error("different spike times and units lengths at sample " +
                                 std::to_string(sample));
    }
    const auto* time_data = static_cast<const double*>(times.p);
    const auto* unit_data = static_cast<const std::int32_t*>(units.p);
    const auto units_per_feature = source_units / static_cast<std::int32_t>(features);
    const auto stored_before = stats.stored;
    stats.total += times.len;

    for (std::size_t i = 0; i < times.len; ++i) {
        const double time = time_data[i];
        const std::int32_t unit = unit_data[i];
        if (!std::isfinite(time) || time < 0.0 || unit < 0 || unit >= source_units) {
            throw std::runtime_error("invalid spike time or unit at sample " + std::to_string(sample));
        }
        stats.max_time = std::max(stats.max_time, time);
        if (time >= duration) {
            ++stats.outside;
            continue;
        }
        // The clamp handles a float rounded to tick 100 just below the window's end.
        const auto tick = std::min(static_cast<std::uint32_t>(time * ticks / duration), ticks - 1);
        const auto band = static_cast<std::uint32_t>(unit / units_per_feature);
        auto& bin = result[tick * features + band];
        if (bin == std::numeric_limits<std::uint8_t>::max()) {
            ++stats.saturated;
            continue;
        }
        stats.occupied_bins += bin == 0;
        ++bin;
        ++stats.stored;
        stats.max_bin_count = std::max(stats.max_bin_count, static_cast<unsigned>(bin));
    }
    stats.empty_samples += stats.stored == stored_before;
}

void write_u32(std::ofstream& out, std::uint32_t value) {
    const std::array<std::uint8_t, 4> bytes{
        static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
        static_cast<std::uint8_t>(value >> 16), static_cast<std::uint8_t>(value >> 24)};
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void write_file(const std::filesystem::path& output, std::uint32_t samples, std::uint32_t features,
                const std::vector<std::uint8_t>& labels, const std::vector<std::uint8_t>& counts) {
    auto staging = output;
    staging += ".part";
    check(std::filesystem::create_directory(staging), "output staging directory already exists");
    const auto part = staging / "data.bin";
    try {
        std::ofstream out(part, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write("SHDBIN01", 8);
        write_u32(out, samples);
        write_u32(out, ticks);
        write_u32(out, features);
        write_u32(out, classes);
        out.write(reinterpret_cast<const char*>(labels.data()), labels.size());
        out.write(reinterpret_cast<const char*>(counts.data()), counts.size());
        out.close();
        std::filesystem::rename(part, output);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(part, ignored);
        std::filesystem::remove(staging, ignored);
        throw;
    }
    std::error_code ignored;
    std::filesystem::remove(staging, ignored);
}

Stats convert(std::uint32_t samples, std::uint32_t features, const char* input, const char* output) {
    check(!std::filesystem::exists(output) || !std::filesystem::equivalent(input, output),
          "input and output refer to the same file");
    const File file(H5Fopen(input, H5F_ACC_RDONLY, H5P_DEFAULT), "cannot open input HDF5 file");
    const Dataset labels_ds(H5Dopen2(file, "/labels", H5P_DEFAULT), "cannot open /labels");
    const Dataset times(H5Dopen2(file, "/spikes/times", H5P_DEFAULT), "cannot open /spikes/times");
    const Dataset units(H5Dopen2(file, "/spikes/units", H5P_DEFAULT), "cannot open /spikes/units");
    const Space labels_space(H5Dget_space(labels_ds), "cannot open /labels dataspace");
    const Space times_space(H5Dget_space(times), "cannot open /spikes/times dataspace");
    const Space units_space(H5Dget_space(units), "cannot open /spikes/units dataspace");
    validate_dataset(labels_ds, labels_space, samples, H5T_INTEGER, false, "/labels");
    validate_dataset(times, times_space, samples, H5T_FLOAT, true, "/spikes/times");
    validate_dataset(units, units_space, samples, H5T_INTEGER, true, "/spikes/units");

    const Type double_vlen(H5Tvlen_create(H5T_NATIVE_DOUBLE), "cannot create HDF5 VLEN double type");
    const Type int_vlen(H5Tvlen_create(H5T_NATIVE_INT32), "cannot create HDF5 VLEN int32 type");
    std::vector<std::int64_t> labels_raw(samples);
    check(H5Dread(labels_ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, labels_raw.data()) >= 0,
          "cannot read /labels");

    Stats stats;
    std::vector<std::uint8_t> labels(samples);
    const auto sample_size = static_cast<std::size_t>(ticks) * features;
    std::vector<std::uint8_t> counts(samples * sample_size);
    for (std::size_t i = 0; i < samples; ++i) {
        const auto label = labels_raw[i];
        if (label < 0 || label >= classes) {
            throw std::runtime_error("invalid label at sample " + std::to_string(i));
        }
        labels[i] = static_cast<std::uint8_t>(label);
        ++stats.label_counts[labels[i]];
    }
    check(std::all_of(stats.label_counts.begin(), stats.label_counts.end(),
                      [](std::uint32_t count) { return count > 0; }),
          "the input split does not include all 20 classes");

    for (hsize_t start = 0; start < samples; start += read_batch) {
        const hsize_t count = std::min(read_batch, static_cast<hsize_t>(samples) - start);
        const Space space(H5Screate_simple(1, &count, nullptr), "cannot create HDF5 batch dataspace");
        const VlenBatch time_batch(times, times_space, double_vlen, space, start, count);
        const VlenBatch unit_batch(units, units_space, int_vlen, space, start, count);
        for (hsize_t i = 0; i < count; ++i) {
            const auto sample = start + i;
            encode_sample(counts.data() + sample * sample_size, time_batch[i], unit_batch[i], sample,
                          features, stats);
        }
    }
    check(stats.total == stats.stored + stats.outside + stats.saturated, "spike accounting mismatch");
    write_file(output, samples, features, labels, counts);
    return stats;
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 4 || argc == 5, "usage: prepare_shd train|test input.h5 output.bin [70|140]");
        const std::string_view split(argv[1]);
        check(split == "train" || split == "test", "the split must be train or test");
        const std::string_view requested_features = argc == 5 ? argv[4] : "70";
        check(requested_features == "70" || requested_features == "140", "band count must be 70 or 140");
        const auto features = requested_features == "140" ? fine_features : default_features;
        const std::uint32_t samples = split == "train" ? 8156 : 2264;
        const Stats stats = convert(samples, features, argv[2], argv[3]);
        std::cout << "split=" << split << " samples=" << samples << " ticks=" << ticks
                  << " features=" << features << " classes=" << classes
                  << " input_spikes=" << stats.total << " stored_spikes=" << stats.stored
                  << " outside_window=" << stats.outside << " saturated_spikes=" << stats.saturated
                  << " occupied_bins=" << stats.occupied_bins << " max_bin_count=" << stats.max_bin_count
                  << " empty_samples=" << stats.empty_samples << " max_time_s=" << std::setprecision(9)
                  << stats.max_time << "\nlabel_counts=";
        for (std::size_t label = 0; label < stats.label_counts.size(); ++label) {
            std::cout << (label == 0 ? "" : ",") << stats.label_counts[label];
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "prepare_shd: " << error.what() << '\n';
        return 1;
    }
}
