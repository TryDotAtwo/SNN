// Exact directed source endpoint type-pair chart for one-byte suffix hazard.
// Physical start interval tickets (fixed input grid), Boolean endpoint
// masks, rational h at each used-prefix cut, empty h0, forced final STOP.
// Coefficient interval is multiplied OUTSIDE each complete component.
// Target hit rows already complete owner-certified physical path mass;
// no target acquisition or hidden offset in denominator. Source only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>
using U=uint64_t;using W=__uint128_t;using I=int64_t;using J=__int128_t;
struct S{U m=0;I e=0;};
struct R{S lo,hi;};
struct Box{U lo=0,hi=0;};
struct Rat{U n,d;};
struct Hit{U s,e,lo,hi;};
struct Comp{U start_off,end_off,hit_off,hit_n;R coeff;};
struct Stats{U work=0,rat_ops=0,box_ops=0,boundary_visits=0,active_rows=0,cell_writes=0,hit_visits=0,components=0,peak_payload=0,shift_min=UINT64_MAX,shift_max=0,complete=0;};
static_assert(sizeof(S)==16&&sizeof(R)==32&&sizeof(Box)==16&&sizeof(Rat)==16&&sizeof(Hit)==32&&sizeof(Comp)==64&&sizeof(Stats)==96);
struct Fail{bool resource;};
static I exp64(J e){if(e<INT64_MIN||e>INT64_MAX)throw Fail{true};return I(e);}
static U u64(W x){if(x>UINT64_MAX)throw Fail{true};return U(x);}
static size_t sz(W x){if(x>SIZE_MAX)throw Fail{true};return size_t(x);}
static unsigned bits(W x){U h=U(x>>64),l=U(x);return h?128u-unsigned(__builtin_clzll(h)):l?64u-unsigned(__builtin_clzll(l)):0;}
static S norm(W x,J e,bool up){
 if(!x)return {};
 int k=int(bits(x))-64;
 if(k<0){x<<=-k;e+=k;}else if(k>0){
  W q=x>>k;if(up&&(x-(q<<k)))++q;x=q;e+=k;
  if(x==(W(1)<<64)){x>>=1;++e;}
 }
 return {U(x),exp64(e)};
}
static bool canon(S x){return x.m?bool(x.m>>63):x.e==0;}
static bool le(S x,S y){return !x.m||(y.m&&(x.e<y.e||(x.e==y.e&&x.m<=y.m)));}
static bool valid(R x){return canon(x.lo)&&canon(x.hi)&&le(x.lo,x.hi);}
static S mul(S x,S y,bool up){return x.m&&y.m?norm(W(x.m)*y.m,J(x.e)+y.e,up):S{};}
static U ticks(S x,U b,bool up){
 if(!x.m)return 0;
 J sh=J(x.e)+b;
 if(sh>=0){
  if(sh>=64)throw Fail{true};
  return u64(W(x.m)<<unsigned(sh));
 }
 J d=-sh;
 if(d>=64)return up?1:0;
 U q=x.m>>unsigned(d);
 if(up&&x.m!=(q<<unsigned(d)))++q;
 return q;
}
static Box plus(Box x,Box y){return {u64(W(x.lo)+y.lo),u64(W(x.hi)+y.hi)};}
static Box shift(Box x,unsigned k){return {u64(W(x.lo)<<k),u64(W(x.hi)<<k)};}
static Box ratio(Box x,U n,U d){
 if(!n||!x.hi)return {};
 if(n==d)return x;
 W a=W(x.lo)*n,b=W(x.hi)*n;
 U lo=U(a/d),hi=U(b/d);if(b%d){if(hi==UINT64_MAX)throw Fail{true};++hi;}
 return {lo,hi};
}
static Box scale(Box x,U in,R c,U out){
 S lo=norm(x.lo,-J(in),false),hi=norm(x.hi,-J(in),true);
 return {ticks(mul(lo,c.lo,false),out,false),ticks(mul(hi,c.hi,true),out,true)};
}
using Clock=std::chrono::steady_clock;
struct Meter{
 Stats s;U work_cap,payload_cap;double seconds;Clock::time_point t=Clock::now();
 Meter(U w,U p,double v):work_cap(w),payload_cap(p),seconds(v){}
 void work(U n=1){if(n>work_cap-s.work)throw Fail{true};s.work+=n;}
 void poll(){if(std::chrono::duration<double>(Clock::now()-t).count()>seconds)throw Fail{true};}
 void mem(W n){if(n>payload_cap)throw Fail{true};s.peak_payload=std::max(s.peak_payload,U(n));}
 Box add(Box a,Box b){work();++s.box_ops;return plus(a,b);}
 Box rat(Box a,U n,U d){work();++s.rat_ops;return ratio(a,n,d);}
 Box rescale(Box a,U b,R c,U out){work();++s.box_ops;return scale(a,b,c,out);}
};
static void check_rat(Rat h){if(!h.d||h.n>h.d)throw Fail{false};}
static bool span(U off,U n,U cap){return off<=cap&&n<=cap-off;}

// Input all actual arrays immutable for call. Label IDs locally dense.
// n=raw byte length, q=n+1 boundary count. h[i] for a NONEMPTY
// prefix ending at boundary i, h0 empty. h[n] ignored (forced STOP).
// start/end arrays component-specific. Target Hit boxes include
// physical start, old hazard path and actual end mask, EXCLUDE coeff.
// Output dense local start×end pair charts of fixed output grid,
// only usable with return0 and stats.complete==1.
extern "C" int endpoint_pairs(
 U n,U ks,U ke,const uint32_t* sl,const uint32_t* el,const Rat*h,Rat h0,
 const Comp*cp,U nc,const Box*starts,U ns,const uint8_t*ends,U ne,const Hit*hits,U nh,
 U in_bits,U out_bits,Box*Z,Box*H,U output_cells,U work_cap,U payload_cap,double seconds,Stats*Sout){
 if(!Sout)return 1;*Sout={};
 Meter M(work_cap,payload_cap,seconds);
 try{
  if(n==UINT64_MAX||!ks||!ke||ks>UINT32_MAX||ke>UINT32_MAX||!sl||!el||!h||!cp||!nc||!starts||!ends||(nh&&!hits)||!Z||!H||!std::isfinite(seconds)||seconds<=0||in_bits>INT64_MAX||out_bits>INT64_MAX)throw Fail{false};
  U q=n+1,k=u64(W(ks)*ke);
  if(k!=output_cells||Z==H)throw Fail{false};
  check_rat(h0);
  // Declared named input/output + scratch arrays. Physical allocator,
  // caller packet creation/labels and actual wall separate.
  W base=W(q)*(sizeof(uint32_t)*2+sizeof(Rat))+W(nc)*sizeof(Comp)+W(ns)*sizeof(Box)+W(ne)+W(nh)*sizeof(Hit)+W(k)*2*sizeof(Box);
  W scratch=W(ks)*(sizeof(U)+sizeof(W))+W(ke)*sizeof(Box);
  M.mem(base+scratch);M.poll();
  M.work(u64(W(2)*k+q));
  std::fill(Z,Z+sz(k),Box{});std::fill(H,H+sz(k),Box{});
  for(U i=0;i<q;++i){
   if(sl[i]>=ks||el[i]>=ke)throw Fail{false};
   check_rat(h[i]);
  }
  std::vector<U> first(sz(ks),q);
  std::vector<W> sums(sz(ks),0);
  std::vector<Box> row(sz(ke));
  M.mem(base+W(first.capacity())*sizeof(U)+W(sums.capacity())*sizeof(W)+W(row.capacity())*sizeof(Box));
  for(U c=0;c<nc;++c){
   M.poll();M.work();const auto&C=cp[c];
   if(!span(C.start_off,q,ns)||!span(C.end_off,q,ne)||!span(C.hit_off,C.hit_n,nh)||!valid(C.coeff))throw Fail{false};
   const Box*A=starts+C.start_off;const uint8_t*E=ends+C.end_off;
   std::fill(first.begin(),first.end(),q);std::fill(sums.begin(),sums.end(),0);
   M.work(u64(W(2)*ks+q));W mx=0;
   for(U i=0;i<q;++i){
    if(A[i].lo>A[i].hi||E[i]>1)throw Fail{false};
    if(A[i].hi){auto u=sl[i];first[u]=std::min(first[u],i);sums[u]+=A[i].hi;mx=std::max(mx,sums[u]);}
   }
   // Per-class full upper mass including BOTH terminal/continuation
   // split ceil rounding. One nonempty and one fresh split at each
   // nonterminal boundary, each increases total by at most 1 tick.
   // All positive partials incl live, accumulated row, injections
   // therefore <= shifted sum of actual start upper tickets + 2q.
   W pad=W(2)*q;
   if(pad>=UINT64_MAX||mx>UINT64_MAX-pad)throw Fail{true};
   unsigned sh=0;
   if(mx)while(sh<63&&(mx<<(sh+1))<=UINT64_MAX-pad)++sh;
   U ib=u64(W(in_bits)+sh);M.s.shift_min=std::min(M.s.shift_min,U(sh));M.s.shift_max=std::max(M.s.shift_max,U(sh));
   for(U u=0;u<ks;++u){
    M.work();
    if(first[u]==q||!C.coeff.hi.m)continue;
    M.poll();++M.s.active_rows;M.work(ke);std::fill(row.begin(),row.end(),Box{});
    Box v{};
    for(U i=first[u];i<q;++i){
     M.work();++M.s.boundary_visits;
     Box a=sl[i]==u?shift(A[i],sh):Box{};
     Box t{};
     if(i==n)t=M.add(v,a); // both terminal and new right-boundary start
     else{
      // v is all previously launched, hence nonempty, intervals.
      t=M.rat(v,h[i].n,h[i].d);
      Box next=M.rat(v,h[i].d-h[i].n,h[i].d);
      if(a.hi){
       if(h0.n)t=M.add(t,M.rat(a,h0.n,h0.d));
       next=M.add(next,h0.n?M.rat(a,h0.d-h0.n,h0.d):a);
      }
      v=next;
     }
     if(E[i]&&t.hi)row[el[i]]=M.add(row[el[i]],t);
    }
    for(U j=0;j<ke;++j){
     M.work();
     if(row[j].hi){
      U p=u*ke+j;Z[p]=M.add(Z[p],M.rescale(row[j],ib,C.coeff,out_bits));++M.s.cell_writes;
     }
    }
   }
   for(U j=0;j<C.hit_n;++j){
    M.work();++M.s.hit_visits;auto x=hits[C.hit_off+j];
    if(x.s>x.e||x.e>n||x.lo>x.hi||(x.hi&&(!A[x.s].hi||!E[x.e])))throw Fail{false};
    if(x.hi&&C.coeff.hi.m){
     U p=U(sl[x.s])*ke+el[x.e];H[p]=M.add(H[p],M.rescale({x.lo,x.hi},in_bits,C.coeff,out_bits));
    }
   }
   ++M.s.components;M.poll();
  }
  M.s.complete=1;*Sout=M.s;return 0;
 }catch(const Fail&e){*Sout=M.s;return e.resource?2:1;}
 catch(const std::bad_alloc&){*Sout=M.s;return 2;}
 catch(const std::exception&){*Sout=M.s;return 1;}
}

