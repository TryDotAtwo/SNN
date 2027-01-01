// Exact directed sparse categorical proper head point, source-only.
// Borrow actual aligned uint16 observed y, R32 inverse strongest old
// target, and ordered uint32 source occurrence indices. No source IO,
// model selection or hidden-state inference. Proper positive reserve.
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <vector>
using U=uint64_t;using I=int64_t;using X=__uint128_t;using E=__int128_t;
struct D{U m;I e;};struct R{D lo,hi;};struct Result{U n;R ratio;R gradient[258];R drop[257];};
static_assert(sizeof(D)==16&&sizeof(R)==32&&sizeof(Result)==16520,"actual sparse head ABI");
static const D Z{0,0},O{U(1)<<63,-63};
static const R one{O,O};
static unsigned bits(X a){U h=U(a>>64),l=U(a);return h?128-__builtin_clzll(h):l?64-__builtin_clzll(l):0;}
static I ex(E a){if(a<INT64_MIN||a>INT64_MAX)throw std::overflow_error("dyad exponent");return I(a);}
static D norm(X a,E e,bool up){
 if(!a)return Z;unsigned b=bits(a);if(b<64)return {U(a)<<(64-b),ex(e-(64-b))};
 unsigned k=b-64;X q=a>>k;if(up&&k&&a!=(q<<k))++q;if(q>>64)return {U(1)<<63,ex(e+k+1)};return {U(q),ex(e+k)};
}
static D num(U n){return norm(n,0,false);}
static int cmp(D a,D b){if(!a.m||!b.m)return (a.m>0)-(b.m>0);if(a.e!=b.e)return a.e>b.e?1:-1;return (a.m>b.m)-(a.m<b.m);}
static bool valid(D a){return a.m?(a.m>>63)!=0:a.e==0;}
static D add(D a,D b,bool up){
 if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)std::swap(a,b);E k=E(a.e)-b.e;U q;
 if(k>=64)q=up?1:0;else{unsigned x=unsigned(k);q=b.m>>x;if(up&&x&&b.m!=(q<<x))++q;}
 return norm(X(a.m)+q,a.e,up);
}
static D mul(D a,D b,bool up){return norm(X(a.m)*b.m,E(a.e)+b.e,up);}
static D quot(D a,D b,bool up){
 if(!b.m)throw std::domain_error("positive divisor");if(!a.m)return Z;X w=X(a.m)<<64,q=w/b.m;if(up&&w%b.m)++q;
 return norm(q,E(a.e)-b.e-64,up);
}
static D divu(D a,U b,bool up){
 if(!b)throw std::domain_error("positive ticket total");if(!a.m)return Z;X w=X(a.m)<<64,q=w/b;if(up&&w%b)++q;return norm(q,E(a.e)-64,up);
}
static R plus(R a,R b){return {add(a.lo,b.lo,false),add(a.hi,b.hi,true)};}
static R times(R a,R b){return {mul(a.lo,b.lo,false),mul(a.hi,b.hi,true)};}
static R rat(R a,U b,U t){return {divu(mul(a.lo,num(b),false),t,false),divu(mul(a.hi,num(b),true),t,true)};}
static R endpoint_ratio(D h,U a,U g,U t){
 // Exact monotonic ratio at one true inverse endpoint, outward.
 R q{h,h};return plus(rat(one,a,t),rat(q,g,t));
}
extern "C" int srh_indexed(const uint16_t*y,const R*inv,U N,const uint32_t*idx,U n,U reserve,const U*extra,double seconds,Result*out){
 try{
  if(!y||!inv||!idx||!extra||!out||!reserve||!n||n>N||N>SIZE_MAX/sizeof(R)||!std::isfinite(seconds)||seconds<=0)return 1;
  U total=reserve;for(unsigned j=0;j<257;j++){if(extra[j]>UINT64_MAX-total)return 1;total+=extra[j];}
  Result a{};a.n=n;a.ratio=one;for(auto&x:a.drop)x=one;
  auto start=std::chrono::steady_clock::now();uint32_t prev=0;
  for(U j=0;j<n;j++){
    if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
    uint32_t i=idx[j];if(i>=N||(j&&i<=prev)||y[i]>256)return 1;prev=i;R h=inv[i];
    if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
    U b=extra[y[i]];R l=endpoint_ratio(h.lo,reserve,b,total),u=endpoint_ratio(h.hi,reserve,b,total);R r{l.lo,u.hi};
    a.ratio=times(a.ratio,r);
    // ∂_a ln(a+g h)=1/r decreasing h;
    // ∂_g ln(a+g h)=h/r increasing h (a>0).
    a.gradient[0]=plus(a.gradient[0],{quot(O,r.hi,false),quot(O,r.lo,true)});
    unsigned k=1+y[i];a.gradient[k]=plus(a.gradient[k],{quot(h.lo,l.hi,false),quot(h.hi,u.lo,true)});
    if(b){
     // Move literal ticket to reserve, hit loss ratio r/(a+g).
     // This uses ONLY current literal hits; all others improve.
     U z=reserve+b;R v=rat(r,total,z);a.drop[y[i]]=times(a.drop[y[i]],v);
    }
  }
  *out=a;return 0;
 }catch(...){return 2;}
}

struct Grad { R reserve,literal; };
struct Aggregate { U n; R g[258]; };
static_assert(sizeof(Grad)==64 && sizeof(Aggregate)==8264,"actual reusable sparse tangent ABI");

extern "C" int srh_tangent_packet(const uint16_t*y,const R*inv,const uint32_t*colors,U N,U G,const U*rows,double seconds,Grad*out,R*raw){
 try{
  if(!y||!inv||!colors||!rows||!out||!raw||!N||!G||G>N||N>SIZE_MAX/sizeof(Grad)||G>SIZE_MAX/(258*sizeof(U))||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();R Z0=one;
  // Validate all physical ticket rows, then each actual event.
  std::vector<U> totals(G);for(U j=0;j<G;j++){if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;const U*x=rows+258*j;U t=x[0];if(!t)return 1;for(unsigned k=1;k<258;k++){if(x[k]>UINT64_MAX-t)return 1;t+=x[k];}totals[j]=t;}
  for(U i=0;i<N;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   if(y[i]>256||colors[i]>=G)return 1;const U*x=rows+258*U(colors[i]);U a=x[0],b=x[1+y[i]],t=totals[colors[i]];
   R h=inv[i];if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
   R l=endpoint_ratio(h.lo,a,b,t),u=endpoint_ratio(h.hi,a,b,t),r{l.lo,u.hi};Z0=times(Z0,r);
   out[i]={{quot(O,r.hi,false),quot(O,r.lo,true)},{quot(h.lo,l.hi,false),quot(h.hi,u.lo,true)}};
  }
  *raw=Z0;return 0;
 }catch(...){return 2;}
}

extern "C" int srh_tangent_colors(const uint16_t*y,const Grad*packet,const uint32_t*colors,U N,U G,double seconds,Aggregate*out){
 try{
  if(!y||!packet||!colors||!out||!N||!G||G>N||G>SIZE_MAX/sizeof(Aggregate)||N>SIZE_MAX/sizeof(Grad)||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();
  std::fill(out,out+G,Aggregate{});
  for(U i=0;i<N;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   if(y[i]>256||colors[i]>=G)return 1;auto&a=out[colors[i]];a.n++;
   const auto&r=packet[i];a.g[0]=plus(a.g[0],r.reserve);unsigned k=1+y[i];a.g[k]=plus(a.g[k],r.literal);
  }
  return 0;
 }catch(...){return 2;}
}
