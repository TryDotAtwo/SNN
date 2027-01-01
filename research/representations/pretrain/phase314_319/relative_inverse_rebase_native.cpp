// Exact directed rebasing of an aligned old target-inverse packet by a
// physical positive simplex of same-source likelihood ratio columns.
// All input endpoints outward; correlations do not affect sound enclosure.
#include "raw_graph_gate_native.cpp"
extern "C" int relative_inverse_rebase(const R*B,const R*const*X,const U*w,U N,U K,R*out,double sec) noexcept {
 try{
  if(!B||!X||!w||!out||!N||!K||K==UINT64_MAX||!w[0]||!std::isfinite(sec)||sec<=0||W(N)*sizeof(R)>SIZE_MAX)throw std::invalid_argument("actual complete aligned source");
  U total=0;for(U j=0;j<=K;j++){if(__builtin_add_overflow(total,w[j],&total)|| (j&&!X[j-1]))throw std::invalid_argument("actual positive physical mixture");}
  auto start=Clock::now();const auto one0=one();
  for(U i=0;i<N;i++){
   frozen_context::timecheck(start,sec);R old=kr(B[i]);if(!old.lo.m||cmpS(old.lo,one0.lo)<0)throw std::invalid_argument("actual inverse old target");
   R ratio=rat(one0,w[0],total);
   for(U j=1;j<=K;j++)if(w[j])ratio=kp(ratio,rat(kr(X[j-1][i]),w[j],total));
   auto q=ncl_online::divR(old,ratio);if(cmpS(q.hi,one0.hi)<0)throw std::logic_error("target probability exceeds one");if(cmpS(q.lo,one0.lo)<0)q.lo=one0.lo;out[i]=kr(q);
  }
  return 0;
 }catch(...){return 1;}
}
