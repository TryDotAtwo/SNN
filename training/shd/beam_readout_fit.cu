#include "beam_readout_fit.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr unsigned threads = 256;
constexpr size_t upload_elements = 4 * 1024 * 1024;
thread_local std::string fit_error;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS status " + std::to_string(status));
}

void check(cusolverStatus_t status, const char* operation) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuSOLVER status " + std::to_string(status));
}

size_t elements(size_t rows, size_t cols) {
    if (rows > std::numeric_limits<size_t>::max() / sizeof(double) / cols)
        throw std::invalid_argument("readout fit matrix is too large");
    return rows * cols;
}

template <class T>
class DeviceArray {
public:
    explicit DeviceArray(size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "allocate readout fit buffer");
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() { cudaFree(data_); }
    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

class Blas {
public:
    Blas() { check(cublasCreate(&handle_), "create readout cuBLAS handle"); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    ~Blas() { cublasDestroy(handle_); }
    cublasHandle_t get() const { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

class Solver {
public:
    Solver() { check(cusolverDnCreate(&handle_), "create readout cuSOLVER handle"); }
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;
    ~Solver() { cusolverDnDestroy(handle_); }
    cusolverDnHandle_t get() const { return handle_; }

private:
    cusolverDnHandle_t handle_ = nullptr;
};

__global__ void convert_to_double(const float* input, double* output, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = input[i];
}

__global__ void add_to_diagonal(double* matrix, size_t size, double value) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) matrix[i * (size + 1)] += value;
}

void upload_double(const float* source, double* dest, size_t count, float* staging) {
    for (size_t offset = 0; offset < count;) {
        const size_t batch = std::min(upload_elements, count - offset);
        check(cudaMemcpy(staging, source + offset, batch * sizeof(float), cudaMemcpyHostToDevice),
              "upload readout feature batch");
        convert_to_double<<<unsigned((batch + threads - 1) / threads), threads>>>(
            staging, dest + offset, batch);
        check(cudaGetLastError(), "convert readout feature batch");
        offset += batch;
    }
}

void validate_solver_info(const DeviceArray<int>& info, const char* operation) {
    int status = 0;
    check(cudaMemcpy(&status, info.get(), sizeof(status), cudaMemcpyDeviceToHost), operation);
    if (status != 0)
        throw std::runtime_error(std::string(operation) + ": solver info " + std::to_string(status));
}

void fit(const float* features, const float* targets, int rows, int cols, const float* regularizers,
         uint32_t regularizer_count, float* coefficients) {
    const size_t gram_size = elements(cols, cols) * sizeof(double);
    const size_t vector_size = elements(cols, 1) * sizeof(double);
    const Blas blas;
    const DeviceArray<double> gram(elements(cols, cols));
    const DeviceArray<double> rhs(cols);
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    {
        const size_t feature_count = elements(rows, cols);
        const DeviceArray<double> x(feature_count);
        const DeviceArray<double> y(rows);
        const DeviceArray<float> staging(std::min(upload_elements, feature_count));
        upload_double(features, x.get(), feature_count, staging.get());
        upload_double(targets, y.get(), rows, staging.get());
        const double one = 1.0, zero = 0.0;
        // A row-major feature matrix is already a column-major transpose.
        check(cublasDsyrk(blas.get(), lower, CUBLAS_OP_N, cols, rows, &one, x.get(), cols,
                          &zero, gram.get(), cols), "compute readout Gram matrix");
        check(cublasDgemv(blas.get(), CUBLAS_OP_N, cols, rows, &one, x.get(), cols, y.get(), 1,
                          &zero, rhs.get(), 1), "compute readout right-hand side");
    }

    double trace = 0.0;
    check(cublasDasum(blas.get(), cols, gram.get(), cols + 1, &trace), "read Gram trace");
    const double scale = trace / cols;
    if (!std::isfinite(scale))
        throw std::invalid_argument("readout features have a non-finite Gram trace");
    if (scale == 0) {
        std::fill_n(coefficients, elements(regularizer_count, cols), 0.0f);
        return;
    }

    const Solver solver;
    const DeviceArray<double> factor(elements(cols, cols));
    const DeviceArray<double> solution(cols);
    const DeviceArray<int> info(1);
    int work_size = 0;
    check(cusolverDnDpotrf_bufferSize(solver.get(), lower, cols, factor.get(), cols, &work_size),
          "size readout Cholesky workspace");
    const DeviceArray<double> work(std::max(work_size, 1));
    std::vector<double> values(cols);
    for (uint32_t index = 0; index < regularizer_count; ++index) {
        check(cudaMemcpy(factor.get(), gram.get(), gram_size, cudaMemcpyDeviceToDevice),
              "copy readout Gram matrix");
        check(cudaMemcpy(solution.get(), rhs.get(), vector_size, cudaMemcpyDeviceToDevice),
              "copy readout right-hand side");
        add_to_diagonal<<<unsigned((size_t(cols) + threads - 1) / threads), threads>>>(
            factor.get(), cols, regularizers[index] * scale);
        check(cudaGetLastError(), "regularize readout Gram matrix");
        check(cusolverDnDpotrf(solver.get(), lower, cols, factor.get(), cols, work.get(), work_size,
                              info.get()), "factor readout Gram matrix");
        validate_solver_info(info, "factor readout Gram matrix");
        check(cusolverDnDpotrs(solver.get(), lower, cols, 1, factor.get(), cols, solution.get(), cols,
                              info.get()), "solve readout weights");
        validate_solver_info(info, "solve readout weights");
        check(cudaMemcpy(values.data(), solution.get(), vector_size, cudaMemcpyDeviceToHost),
              "copy solved readout weights");
        float* output = coefficients + size_t(index) * cols;
        for (int col = 0; col < cols; ++col) {
            if (!std::isfinite(values[col])
                || std::abs(values[col]) > std::numeric_limits<float>::max())
                throw std::runtime_error("non-finite readout coefficient");
            output[col] = static_cast<float>(values[col]);
        }
    }
}

}  // namespace

extern "C" int beam_fit_readout_ridge(
    const float* features, const float* targets, uint32_t rows, uint32_t cols,
    const float* regularizers, uint32_t regularizer_count, float* coefficients) {
    try {
        if (!features || !targets || !regularizers || !coefficients || !rows || !cols ||
            !regularizer_count || rows > unsigned(std::numeric_limits<int>::max()) ||
            cols >= unsigned(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid readout fit input");
        elements(regularizer_count, cols);
        for (uint32_t i = 0; i < regularizer_count; ++i) {
            if (!std::isfinite(regularizers[i]) || regularizers[i] <= 0.0f)
                throw std::invalid_argument("readout ridge values must be finite and positive");
        }
        for (uint32_t row = 0; row < rows; ++row) {
            if (!std::isfinite(targets[row]))
                throw std::invalid_argument("readout target is not finite");
        }
        fit(features, targets, int(rows), int(cols), regularizers, regularizer_count, coefficients);
        fit_error.clear();
        return 0;
    } catch (const std::exception& error) {
        fit_error = error.what();
        return 1;
    }
}

extern "C" const char* beam_readout_fit_error() { return fit_error.c_str(); }
