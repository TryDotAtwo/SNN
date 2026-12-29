#pragma once

#include "shd_cuda.hpp"

extern "C" {
// Features are row-major. Center the data beforehand if fitting an intercept.
// For each positive regularizer, solve (X^T X + lambda I) w = X^T y with
// lambda = regularizer * mean(diag(X^T X)). The zero-feature case returns zero.
// Output is regularizer_count consecutive vectors of length cols.
SHD_API int beam_fit_readout_ridge(
    const float* features, const float* targets, uint32_t rows, uint32_t cols,
    const float* regularizers, uint32_t regularizer_count, float* coefficients);
SHD_API const char* beam_readout_fit_error();
}
