#include <cuda_fp16.h>
#include <cstdio>

int main() {
    const half raw = __float2half_rn(8.f);
    const half threshold = __float2half_rn(0.50048828125f);
    const float fp32_margin = __half2float(raw) - __half2float(threshold);
    const float executed_margin = __half2float(__hsub(raw, threshold));
    if (fp32_margin != 7.49951171875f || executed_margin != 7.5f) return 1;

    for (unsigned count = 0; count <= 30; ++count) {
        const float forward = __half2float(__float2half_rn(float(count) * (1.f / 30.f)));
        const float backward = __half2float(__float2half_rn(float(count) / 30.f));
        if (forward != backward) return 2;
    }
    std::printf("dResetMix operand: FP32 %.11f, executed FP16 %.11f; all 31 portal rates agree\n",
                fp32_margin, executed_margin);
}
