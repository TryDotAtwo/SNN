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
#include <utility>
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

// Actual amplitude-bin moment compression. Each input bin is a
// declared same-target occurrence subset (wrapper groups by actual
// y, normalized inverse mantissa prefix and exponent). For all proper
// reserve+literal rows, harmonic <= geometric <= arithmetic gives
// weighted lower/upper source score. No floating model decision.
struct BinRec { U n; U y; R h; };
static_assert(sizeof(BinRec)==48,"actual positive weighted head bin ABI");
static R power(R a,U n){R r=one;while(n){if(n&1)r=times(r,a);n>>=1;if(n)a=times(a,a);}return r;}
extern "C" int srh_bin_indexed(const uint16_t*y,const R*inv,U N,const uint32_t*idx,U n,const uint32_t*bid,U m,double seconds,BinRec*out,D*gap){
 try{
  if(!y||!inv||!idx||!bid||!out||!gap||!n||n>N||!m||m>n||N>SIZE_MAX/sizeof(R)||n>SIZE_MAX/sizeof(uint32_t)||m>SIZE_MAX/sizeof(BinRec)||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();std::fill(out,out+m,BinRec{});uint32_t prev=0;
  for(U j=0;j<n;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   uint32_t i=idx[j],b=bid[j];if(i>=N||(j&&i<=prev)||b>=m||y[i]>256)return 1;prev=i;
   const R h=inv[i];if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
   auto&q=out[b];if(q.n&&q.y!=y[i])return 1;q.y=y[i];q.n++;
   // During aggregation h.lo is upper sum of reciprocals;
   // h.hi is upper sum of inverse probabilities.
   q.h.lo=add(q.h.lo,quot(O,h.lo,true),true);q.h.hi=add(q.h.hi,h.hi,true);
  }
  D g=O;U total=0;
  for(U j=0;j<m;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   auto&q=out[j];if(!q.n||q.n>n-total)return 1;total+=q.n;
   q.h={quot(num(q.n),q.h.lo,false),divu(q.h.hi,q.n,true)};
   if(cmp(q.h.lo,O)<0)q.h.lo=O; // actual h>=1, so harmonic>=1
   if(cmp(q.h.hi,q.h.lo)<0)return 1;
   D z=quot(q.h.hi,q.h.lo,true);g=mul(g,power(R{z,z},q.n).hi,true);
  }
  if(total!=n)return 1;*gap=g;return 0;
 }catch(...){return 2;}
}

extern "C" int srh_bin_point(const BinRec*rows,U m,U reserve,const U*extra,double seconds,Result*out){
 try{
  if(!rows||!m||!reserve||!extra||!out||m>SIZE_MAX/sizeof(BinRec)||!std::isfinite(seconds)||seconds<=0)return 1;
  U total=reserve;for(unsigned j=0;j<257;j++){if(extra[j]>UINT64_MAX-total)return 1;total+=extra[j];}
  auto start=std::chrono::steady_clock::now();Result a{};a.ratio=one;for(auto&x:a.drop)x=one;
  for(U j=0;j<m;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   auto&q=rows[j];if(!q.n||q.n>UINT64_MAX-a.n||q.y>256||!valid(q.h.lo)||!valid(q.h.hi)||cmp(q.h.lo,O)<0||cmp(q.h.lo,q.h.hi)>0)return 1;
   a.n+=q.n;U b=extra[q.y];R l=endpoint_ratio(q.h.lo,reserve,b,total),h=endpoint_ratio(q.h.hi,reserve,b,total);
   a.ratio=times(a.ratio,power(R{l.lo,h.hi},q.n));
   // Tangent is of the concave arithmetic-mean UPPER envelope,
   // at exact stored dyadic A=q.h.hi (NOT the actual raw gradient).
   R w{num(q.n),num(q.n)};
   a.gradient[0]=plus(a.gradient[0],times(w,{quot(O,h.hi,false),quot(O,h.lo,true)}));
   unsigned k=1+q.y;a.gradient[k]=plus(a.gradient[k],times(w,{quot(q.h.hi,h.hi,false),quot(q.h.hi,h.lo,true)}));
  }
  *out=a;return 0;
 }catch(...){return 2;}
}

// Exact paired likelihood delta at actual changed event positions.
// Same strongest-old target inverse and proper old/new row, monotone
// linear-fractional h direction avoids decorrelating the same h.
extern "C" int srh_paired_indexed(const uint16_t*y,const R*inv,U N,const uint32_t*idx,U n,const uint32_t*oldrow,const uint32_t*newrow,U G,const U*rows,double seconds,R*out){
 try{
  if(!y||!inv||!idx||!oldrow||!newrow||!rows||!out||!n||n>N||!G||N>SIZE_MAX/sizeof(R)||n>SIZE_MAX/sizeof(uint32_t)||G>SIZE_MAX/(258*sizeof(U))||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();std::vector<U> totals(G);
  for(U j=0;j<G;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   const U*x=rows+258*j;U t=x[0];if(!t)return 1;for(unsigned k=1;k<258;k++){if(x[k]>UINT64_MAX-t)return 1;t+=x[k];}totals[j]=t;
  }
  R Z0=one;uint32_t prev=0;
  for(U j=0;j<n;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   uint32_t i=idx[j],a=oldrow[j],b=newrow[j];if(i>=N||(j&&i<=prev)||a>=G||b>=G||y[i]>256)return 1;prev=i;if(a==b)continue;
   R h=inv[i];if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
   const U*x=rows+258*U(a),*z=rows+258*U(b);U gx=x[1+y[i]],gz=z[1+y[i]];
   bool inc=X(gz)*x[0]>=X(gx)*z[0];D l=inc?h.lo:h.hi,u=inc?h.hi:h.lo;
   auto d=[&](D v){R p=endpoint_ratio(v,x[0],gx,totals[a]),q=endpoint_ratio(v,z[0],gz,totals[b]);return R{quot(q.lo,p.hi,false),quot(q.hi,p.lo,true)};};
   R ql=d(l),qh=d(u);Z0=times(Z0,{ql.lo,qh.hi});
  }
  *out=Z0;return 0;
 }catch(...){return 2;}
}

// Complete grouped fixed-head parity rewards. Each group corresponds
// to one actual source term/parity mask; rows0/rows1 are physical
// proper head laws for the two bit values. Common h correlation
// retained exactly and group products positive.
extern "C" int srh_parity_profile(const uint16_t*y,const R*inv,U N,const uint32_t*groups,U G,const uint32_t*rows0,const uint32_t*rows1,U K,const U*rows,double seconds,R*out){
 try{
  if(!y||!inv||!groups||!rows0||!rows1||!rows||!out||!N||!G||G>N||!K||N>SIZE_MAX/sizeof(R)||G>SIZE_MAX/sizeof(R)||K>SIZE_MAX/(258*sizeof(U))||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();std::vector<U> totals(K);std::fill(out,out+G,one);
  for(U j=0;j<K;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   const U*x=rows+258*j;U t=x[0];if(!t)return 1;for(unsigned k=1;k<258;k++){if(x[k]>UINT64_MAX-t)return 1;t+=x[k];}totals[j]=t;
  }
  for(U i=0;i<N;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   uint32_t g=groups[i],a=rows0[i],b=rows1[i];if(g>=G||a>=K||b>=K||y[i]>256)return 1;if(a==b)continue;
   R h=inv[i];if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
   const U*x=rows+258*U(a),*z=rows+258*U(b);U gx=x[1+y[i]],gz=z[1+y[i]];
   bool inc=X(gz)*x[0]>=X(gx)*z[0];D l=inc?h.lo:h.hi,u=inc?h.hi:h.lo;
   auto d=[&](D v){R p=endpoint_ratio(v,x[0],gx,totals[a]),q=endpoint_ratio(v,z[0],gz,totals[b]);return R{quot(q.lo,p.hi,false),quot(q.hi,p.lo,true)};};
   R ql=d(l),qh=d(u);out[g]=times(out[g],{ql.lo,qh.hi});
  }
  return 0;
 }catch(...){return 2;}
}

// Same directed integer atanh-series bound as source log_ticks.
// Native signed int64 fast path; wide exponent/tick values refuse
// and caller uses exact Python integer logdy on retained R32 product.
struct LogPair { I lo,hi; };
static_assert(sizeof(LogPair)==16,"actual signed log interval ABI");
static U cdiv(X a,X b){return U(a/b+(a%b!=0));}
static std::pair<U,U> ln_grid(X n,X d,unsigned bits){
 U S=U(1)<<bits;U l=U(X(S)*(n-d)/(n+d)),h=cdiv(X(S)*(n-d),n+d),pl=l,ph=h,sl=0,sh=0;
 U ll=U(X(l)*l/S),hh=cdiv(X(h)*h,S);
 for(unsigned j=0;j<(bits+2)/3+2;j++){
  U c=2*j+1;sl+=2*pl/c;sh+=cdiv(X(2)*ph,c);pl=U(X(pl)*ll/S);ph=cdiv(X(ph)*hh,S);
 }
 return {sl,sh+3*ph};
}
extern "C" int srh_log_pairs(const R*rows,U n,unsigned bits,double seconds,LogPair*out){
 try{
  if(!rows||!out||!n||n>SIZE_MAX/sizeof(R)||bits<2||bits>55||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();U S=U(1)<<bits;auto L2=ln_grid(2,1,bits);if(!L2.first)return 1;
  auto logone=[&](D x,bool up){
   if(!x.m||!valid(x))throw std::invalid_argument("actual normalized positive log");
   if(x.m==(U(1)<<63))return ex((E(x.e)+63)*S);
   auto q=ln_grid(X(x.m),X(U(1)<<63),bits);E z=(E(x.e)+63)*S;
   z+=up?E(cdiv(X(S)*q.second,L2.first)):E(X(S)*q.first/L2.second);
   return ex(z);
  };
  for(U i=0;i<n;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   if(cmp(rows[i].lo,rows[i].hi)>0)return 1;out[i]={logone(rows[i].lo,false),logone(rows[i].hi,true)};
  }
  return 0;
 }catch(...){return 2;}
}

// Additive positive sufficient cells for complete universal response
// classes × inverse amplitude bin. h.lo stores upper reciprocal SUM;
// h.hi stores upper inverse SUM. These sums are NOT a mean/interval
// until a later actual class coarsening normalizes them.
extern "C" int srh_bin_sufficient(const uint16_t*y,const R*inv,U N,const uint32_t*cell,U G,double seconds,BinRec*out){
 try{
  if(!y||!inv||!cell||!out||!N||!G||G>N||N>SIZE_MAX/sizeof(R)||G>SIZE_MAX/sizeof(BinRec)||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();std::fill(out,out+G,BinRec{});
  for(U i=0;i<N;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   uint32_t j=cell[i];if(j>=G||y[i]>256)return 1;R h=inv[i];
   if(!valid(h.lo)||!valid(h.hi)||cmp(h.lo,O)<0||cmp(h.lo,h.hi)>0)return 1;
   auto&q=out[j];if(q.n&&q.y!=y[i])return 1;q.n++;q.y=y[i];
   q.h.lo=add(q.h.lo,quot(O,h.lo,true),true);q.h.hi=add(q.h.hi,h.hi,true);
  }
  for(U j=0;j<G;j++)if(!out[j].n)return 1;return 0;
 }catch(...){return 2;}
}

extern "C" int srh_bin_merge(const BinRec*cell,U N,const uint32_t*dest,U G,double seconds,BinRec*out,D*gap){
 try{
  if(!cell||!dest||!out||!gap||!N||!G||G>N||N>SIZE_MAX/sizeof(BinRec)||G>SIZE_MAX/sizeof(BinRec)||!std::isfinite(seconds)||seconds<=0)return 1;
  auto start=std::chrono::steady_clock::now();std::fill(out,out+G,BinRec{});
  for(U i=0;i<N;i++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   uint32_t j=dest[i];const auto&c=cell[i];if(j>=G||!c.n||c.y>256||!c.h.lo.m||!c.h.hi.m||!valid(c.h.lo)||!valid(c.h.hi))return 1;
   auto&q=out[j];if(c.n>UINT64_MAX-q.n||(q.n&&q.y!=c.y))return 1;q.n+=c.n;q.y=c.y;
   q.h.lo=add(q.h.lo,c.h.lo,true);q.h.hi=add(q.h.hi,c.h.hi,true);
  }
  D g=O;
  for(U j=0;j<G;j++){
   if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 2;
   auto&q=out[j];if(!q.n)return 1;
   q.h={quot(num(q.n),q.h.lo,false),divu(q.h.hi,q.n,true)};
   if(cmp(q.h.lo,O)<0)q.h.lo=O;
   if(cmp(q.h.hi,q.h.lo)<0)return 1;
   D z=quot(q.h.hi,q.h.lo,true);g=mul(g,power(R{z,z},q.n).hi,true);
  }
  *gap=g;return 0;
 }catch(...){return 2;}
}
