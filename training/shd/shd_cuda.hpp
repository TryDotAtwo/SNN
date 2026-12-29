#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define SHD_API __declspec(dllexport)
#else
#define SHD_API __attribute__((visibility("default")))
#endif

struct ShdMetrics {
    double loss;
    double accuracy;
    double seconds;
    uint32_t samples;
    uint32_t nonzero_recurrent_updates;
};

extern "C" {
SHD_API void* shd_create(const char* model, int hidden, int ticks, int features,
                         int classes, int batch, uint32_t seed);
SHD_API int shd_upload(void* handle, const uint8_t* frames, const uint8_t* labels,
                       uint32_t samples, int split);
// Streaming adaptive models start one new stream per call and consume indices in order.
SHD_API int shd_epoch(void* handle, int split, const uint32_t* indices, uint32_t count,
                      int training, float lr, ShdMetrics* out);
// Optional prediction-only fast path in the production graph backend.
SHD_API int shd_infer(void* handle, int split, const uint32_t* indices, uint32_t count,
                     ShdMetrics* out);
// CUDA event time of the last prediction stream's recurrent kernel.
SHD_API int shd_last_inference_kernel_seconds(void* handle, double* out);
SHD_API size_t shd_weights(void* handle, float* out, size_t capacity);
SHD_API int shd_restore(void* handle, const float* weights, size_t count);
// Full-adaptive only. Derives the 140 gains from the original checkpoint each time.
SHD_API int shd_set_input_scale(void* handle, const float* weights, size_t count, float scale);
// The native LEAK experiment imports only the thresholds of this checkpoint.
SHD_API int shd_init_frozen_thresholds(void* handle, const float* checkpoint, size_t count);
// Warm-start the adaptive model from a compatible trained checkpoint.
SHD_API int shd_init_adaptive_checkpoint(void* handle, const float* weights, size_t count);
SHD_API const char* shd_error();
SHD_API void shd_destroy(void* handle);
}
