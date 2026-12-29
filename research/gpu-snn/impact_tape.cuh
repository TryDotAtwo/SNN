// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace perturb {
using L=unsigned long long;
struct Tape {
    const L* baseline;
    L* raster;
    unsigned* publication;
    unsigned source, generation, hold, edits;
};
__device__ __forceinline__ L bits(unsigned word) {
    // Exactly +1 or 0 in each half. No thresholding of an analogue value.
    return ((word>>10)&1u)|((word>>25)&2u);
}
__device__ __forceinline__ unsigned halves(L code,unsigned shift) {
    unsigned x=unsigned(code>>shift);
    return (x&1?0x3c00u:0u)|(x&2?0x3c000000u:0u);
}
}
