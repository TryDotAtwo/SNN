// Exact signed int64 CSR reduction after the caller's gross-bound certificate.
// CPU reference to the proposed CUDA segmented reduction ABI. No FP, no heap.
#include <cstdint>
#include <cstddef>
#include <limits>
extern "C" int log_score_csr(
    const int64_t* offsets, const uint32_t* ids, const int64_t* coeff,
    const int64_t* lower, const int64_t* upper, size_t rows, size_t terms,
    size_t masses, int64_t* out_lower, int64_t* out_upper) {
  if (offsets[0]!=0 || offsets[rows]<0 || size_t(offsets[rows])!=terms) return 1;
  for (size_t r=0;r<rows;++r) {
    int64_t a=offsets[r],b=offsets[r+1];
    if(a<0 || b<a || size_t(b)>terms) return 2;
    __int128 lo=0,hi=0;
    for(int64_t i=a;i<b;++i){
      uint32_t j=ids[i]; if(j>=masses || lower[j]<0 || upper[j]<lower[j]) return 3;
      int64_t c=coeff[i];
      lo+=(__int128)c*(c>=0?lower[j]:upper[j]);
      hi+=(__int128)c*(c>=0?upper[j]:lower[j]);
      // Reject invalid input instead of relying on signed overflow.
      if(lo<INT64_MIN || lo>INT64_MAX || hi<INT64_MIN || hi>INT64_MAX) return 4;
    }
    out_lower[r]=(int64_t)lo;out_upper[r]=(int64_t)hi;
  }
  return 0;
}
