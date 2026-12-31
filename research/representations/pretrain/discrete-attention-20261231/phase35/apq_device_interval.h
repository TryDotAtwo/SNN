#pragma once
// Positive directed intervals. Host path assumes IEEE RN and no fast-math;
// CUDA path uses nextafter around correctly rounded RN operations; no fast-math or FTZ. Any inf/nonfinite or
// unresolved comparison requires full exact fallback, before mutation.
#include <cmath>
#include <cstdint>
#include <limits>
#ifdef __CUDACC__
#define APQ_HD __host__ __device__
#else
#define APQ_HD
#endif
template<class F> struct APQI{
 F lo,hi;
 APQ_HD static F down(F x){
#ifdef __CUDA_ARCH__
  if constexpr(sizeof(F)==4)return x>F(0)?nextafterf(x,F(0)):F(0);else return x>F(0)?nextafter(x,F(0)):F(0);
#else
  return x>F(0)?std::nextafter(x,F(0)):F(0);
#endif
 }
 APQ_HD static F up(F x){
#ifdef __CUDA_ARCH__
  if constexpr(sizeof(F)==4)return nextafterf(x,F(INFINITY));else return nextafter(x,F(INFINITY));
#else
  return std::nextafter(x,F(INFINITY));
#endif
 }
 APQ_HD static APQI exact(F x){return{x,x};}
 APQ_HD static APQI integer(uint64_t x){
  F q=F(x);
  // A conservative enclosure, exact for the uniformly exactly representable range.
  if(x<=(uint64_t(1)<<std::numeric_limits<F>::digits))return exact(q);
  return {down(q),up(q)};
 }
 APQ_HD static APQI dyadic(int a){
#ifdef __CUDA_ARCH__
  F x;if constexpr(sizeof(F)==4)x=ldexpf(F(1),a);else x=ldexp(F(1),a);
#else
  F x=std::ldexp(F(1),a);
#endif
  if(x>F(0)&&x<F(INFINITY))return exact(x);
  return {F(0),F(INFINITY)};
 }
 APQ_HD bool good()const{return lo>=F(0)&&hi>=lo&&hi<F(INFINITY);}
 APQ_HD APQI operator+(APQI b)const{
  if(hi==0)return b;if(b.hi==0)return *this;
  return {down(lo+b.lo),up(hi+b.hi)};
 }
 APQ_HD APQI operator*(APQI b)const{
  if(hi==F(0)||b.hi==F(0))return exact(F(0));
  return {down(lo*b.lo),up(hi*b.hi)};
 }
 APQ_HD APQI operator/(APQI b)const{
  if(b.lo<=F(0))return {F(0),F(INFINITY)};
  if(hi==F(0))return exact(F(0));
  return {down(lo/b.hi),up(hi/b.lo)};
 }
};
// Nonnegative scores s[y] already include ticket mass; all entries and
// unseen support representative are selected by exact structural theorem.
// Returns lexicographic winner only if strict margin is certified.
template<class F> APQ_HD int apq_rank(const APQI<F>*s,const bool*active,int n){
 int best=-1;for(int i=0;i<n;i++)if(active[i]){
  if(!s[i].good())return -1;
  if(best<0||s[i].lo>s[best].lo)best=i;
 }
 if(best<0)return -1;
 for(int i=0;i<n;i++)if(active[i]&&i!=best){
  if(s[best].lo>s[i].hi)continue;
  if(i>best&&s[best].lo==s[i].hi&&s[best].lo==s[best].hi&&s[i].lo==s[i].hi)continue;
  return -1;
 }
 return best;
}
template<class F> APQ_HD bool apq_project(const APQI<F>*m,int K,int D,int*out){
 using I=APQI<F>;I total=I::exact(F(0));for(int j=0;j<K;j++){if(!m[j].good())return false;total=total+m[j];}
 if(!total.good()||total.lo<=F(0))return false;
 int M=D-K+1,sum=0;
 for(int j=0;j<K;j++){
  I z=I::integer(M)*m[j]/total;if(!z.good())return false;
#ifdef __CUDA_ARCH__
  F a=ceil(z.lo),b=ceil(z.hi);
#else
  F a=std::ceil(z.lo),b=std::ceil(z.hi);
#endif
  if(a!=b||a<F(1)||a>=F(D))return false;
  out[j]=int(a);sum+=out[j];
 }
 if(sum>D)return false;
 while(sum<D){
  int best=0;
  for(int j=1;j<K;j++){
   I a=I::integer(out[j])*m[best],b=I::integer(out[best])*m[j];
   if(!a.good()||!b.good())return false;
   if(a.hi<b.lo)best=j;
   else if(a.lo>=b.hi){}
   else return false;
  }
  out[best]++;sum++;
 }
 return true;
}
#undef APQ_HD
