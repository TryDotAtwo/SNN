#pragma once

#include "shd_cuda.hpp"

extern "C" {
// Row-major features and frontier_count+1 offsets into their rows. State IDs
// identify raw duplicates within each frontier. Distance 255 masks a row.
// Initial and returned weights are in the native beam head's distance/16 units.
// Checkpoints are consecutive vectors of length cols, one per epoch. Loss is
// averaged across supervised frontiers; pairs_by_epoch counts raw comparisons.
SHD_API int beam_fit_readout_topk(
    const float* features, uint32_t rows, uint32_t cols,
    const uint32_t* frontiers, uint32_t frontier_count,
    const uint32_t* state_ids, const uint8_t* distances, const float* initial,
    uint32_t width, uint32_t epochs, float* weights_by_epoch,
    double* loss_by_epoch, uint64_t* pairs_by_epoch);
SHD_API const char* beam_topk_fit_error();
}
