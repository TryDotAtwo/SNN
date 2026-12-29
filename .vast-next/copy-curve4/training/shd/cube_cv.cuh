#pragma once
// Included after cube_train_io.cuh. Predict each ROI's unscaled input
// derivative from that ROI's two pooled-feature adjoints. One thread owns
// a column across all 32 boards, including its lagged regression state.
namespace cube_cv {
constexpr int n = cube_train_io::regions;
constexpr int batch = cube_train_io::batch;
constexpr int width = cube_train_io::features;
static_assert(width == 2*n && batch == 32);

// Exponential average of five uncentered second moments, one observation
// per batch (the mean of the k exact rows). Ridge scales with feature energy.
constexpr int fields = 5;
constexpr float alpha = 1.f / 64.f;
constexpr float relative_ridge = 0.01f;
constexpr float ridge_floor = 1.e-12f;

template<bool Predict>
__global__ void complete(const float* pooled, float* drive, float* moments, int k,
                         bool correct) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const float inv_k = 1.f / float(k);
    const float inverse_probability = float(batch) * inv_k;
    if constexpr (!Predict) {
        // Plain subsampling. Do not read uninitialized rows or fit a model.
        #pragma unroll 4
        for (int s = 0; s < batch; ++s) {
            const int i = s*n + r;
            drive[i] = s < k ? inverse_probability * drive[i] : 0.f;
        }
        return;
    }

    // Solve (E[x x^T] + lambda I) [a,b]^T = E[x g]. Only earlier
    // batches contribute. With zero history both coefficients are zero.
    const float xx = moments[r], xy = moments[n+r], yy = moments[2*n+r];
    const float xg = moments[3*n+r], yg = moments[4*n+r];
    const float ridge = ridge_floor + (0.5f * relative_ridge) * (xx + yy);
    const float u = xx + ridge, v = yy + ridge;
    const float inv_det = 1.f / fmaf(u, v, -xy * xy);
    const float a = fmaf(v, xg, -xy * yg) * inv_det;
    const float b = fmaf(u, yg, -xy * xg) * inv_det;

    float sxx = 0.f, sxy = 0.f, syy = 0.f, sxg = 0.f, syg = 0.f;
    #pragma unroll 4
    for (int s = 0; s < batch; ++s) {
        const int i = s*n + r;
        const float x = pooled[s*width + r], y = pooled[s*width + n + r];
        const float estimate = fmaf(a, x, b*y);
        float result = estimate;
        if (s < k) {
            const float g = drive[i];
            sxx = fmaf(x,x,sxx);
            sxy = fmaf(x,y,sxy);
            syy = fmaf(y,y,syy);
            sxg = fmaf(x,g,sxg);
            syg = fmaf(y,g,syg);
            // Under uniform sampling without replacement, E[I_s] = k/32.
            // The expectation then equals the exact per-board gradient.
            // Without correction the k gradients retain unit weight. This
            // trades bias for less amplification of the prediction residual.
            result = !correct || k == batch ? g : fmaf(inverse_probability, g - estimate, estimate);
        }
        drive[i] = result;
    }
    // Use only the raw k derivatives, never predictions or corrected values.
    moments[r]     = fmaf(alpha, sxx*inv_k - xx, xx);
    moments[n+r]   = fmaf(alpha, sxy*inv_k - xy, xy);
    moments[2*n+r] = fmaf(alpha, syy*inv_k - yy, yy);
    moments[3*n+r] = fmaf(alpha, sxg*inv_k - xg, xg);
    moments[4*n+r] = fmaf(alpha, syg*inv_k - yg, yg);
}
} // namespace cube_cv

struct CubeDriveEstimate {
    Device<float> adjoints, moments;

    void bind() {
        adjoints.resize(cube_cv::batch * cube_cv::width);
        moments.resize(cube_cv::fields * cube_cv::n);
        moments.zero();
    }

    // Destination of CubeTrainIO::project for every sample, before the
    // interval and neuron-count factors of hybrid_regional_adjoint.
    float* pooled(int idx) const {
        return adjoints.get() + idx * cube_cv::width;
    }

    // First k drive rows come from hybrid_drive_adjoint. All 32 rows
    // are consumed by CubeTrainIO::update, which already divides by 32.
    void finish(float* drive_in_out, int k, bool predict, bool correct) {
        if (k < 1 || k > cube_cv::batch || !drive_in_out || !moments.get())
            throw std::invalid_argument("invalid cube gradient estimator input");
        constexpr int lanes = 32;
        constexpr int blocks = (cube_cv::n + lanes - 1) / lanes;
        if (predict)
            cube_cv::complete<true><<<blocks,lanes>>>(adjoints.get(), drive_in_out, moments.get(), k, correct);
        else
            cube_cv::complete<false><<<blocks,lanes>>>(adjoints.get(), drive_in_out, moments.get(), k, correct);
        CUDA_CHECK(cudaGetLastError());
    }
};
