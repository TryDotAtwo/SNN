// One-call actual DGR1/DPR1 directed teacher target ledger.
// Same installed interval observer, no second probability law.
// Caller owns aligned 32-byte R packet and optional uint64 prefix.
#include "dgr_online.cpp"
#include <cmath>
namespace dgr_targets {
using namespace dgr_online;
using frozen_context::timecheck;
using frozen_context::QI;
struct LedgerStats{
 U requested=0,capacity=0,docs_requested=0,targets_written=0,committed=0,docs_done=0,
 reason=0,prefix_bits=0,prefix_rows=0,prefix_reason=0,external_bytes=0,named_limit=0,
 resident_start=0,resident_end=0,base_named_start=0,base_named_end=0,cache_evicted=0,log_evals=0;
 double seconds=0,observe_seconds=0,log_seconds=0,validation_seconds=0;
};
static_assert(sizeof(R)==32&&sizeof(S)==16&&sizeof(LedgerStats)==176);
struct Address{uintptr_t a=0,b=0;};
static Address region(const void*p,W n,U align=1){
 if(!n)return {};
 if(!p||n>SIZE_MAX||n>UINTPTR_MAX)throw std::invalid_argument("DGR target packet extent");
 auto a=reinterpret_cast<uintptr_t>(p);if(a%align||n>W(UINTPTR_MAX-a))throw std::invalid_argument("DGR target pointer alignment/extent");
 return {a,a+uintptr_t(n)};
}
static bool overlaps(Address a,Address b){return a.a!=a.b&&b.a!=b.b&&a.a<b.b&&b.a<a.b;}
static void validate(R p){
 // Same native R32 value returned exactly, not re-rounded. The actual
 // source ledger consumer requires a strictly positive lower and <=1
 // upper. Invalid/unresolved record is never published as valid row.
 kr(p);S one0=norm(W(1),0,false);
 if(!p.lo.m||cmpS(p.hi,one0)>0)throw std::domain_error("DGR positive proper target interval");
}
static U nll_upper(R p,unsigned bits,frozen_context::Log&L,U previous){
 // One directed lower mantissa logarithm suffices for an NLL upper.
 // Independent existing integer squaring implementation from FNG.
 U lo=L.fraction(p.lo.m,false);QI z=(QI(p.lo.e)+63)*(QI(1)<<bits)+lo;
 if(z>0)throw std::logic_error("DGR positive target log lower");
 W q=W(-z);if(q>W(UINT64_MAX-previous))throw std::overflow_error("DGR uint64 prefix upper");
 return previous+U(q);
}
extern "C" int dgr_target_ledger(void*ptr,const void*raw,U n,const U*off,U nd,
 void*targets,U capacity,U*prefix,U prefix_capacity,unsigned bits,U total_cap,double seconds,LedgerStats*out)noexcept{
 if(!out)return 2;auto t=Clock::now();LedgerStats s;s.requested=n;s.capacity=capacity;s.docs_requested=nd;s.prefix_bits=bits;
 GInterval*x=nullptr;bool begun=false;
 try{
  if(!ptr||!std::isfinite(seconds)||seconds<=0||!total_cap||capacity!=n||nd==UINT64_MAX||!nd&&n||
    bits>55||bits&&prefix_capacity!=n+W(1)||!bits&&(prefix||prefix_capacity))throw std::invalid_argument("DGR actual target ledger contract");
  std::array<Address,5>P={region(raw,n),region(off,W(nd+1)*sizeof(U),alignof(U)),region(targets,W(capacity)*sizeof(R),alignof(R)),
   region(prefix,W(prefix_capacity)*sizeof(U),alignof(U)),region(out,sizeof(LedgerStats),alignof(LedgerStats))};
  // Native caller must not alias raw, offsets, output or receipt.
  for(unsigned i=0;i<P.size();i++)for(unsigned j=0;j<i;j++)if(overlaps(P[i],P[j]))return 2;
  if(off[0]||off[nd]!=n)throw std::invalid_argument("DGR actual doc framing");
  for(U j=0;j<nd;j++){timecheck(t,seconds);if(off[j]>off[j+1])throw std::invalid_argument("DGR actual doc offsets");}
  W ext=W(n)+W(nd+1)*sizeof(U)+W(capacity)*sizeof(R)+W(prefix_capacity)*sizeof(U)+sizeof(LedgerStats);
  s.external_bytes=checked(ext);s.named_limit=total_cap;if(ext>=total_cap)throw std::length_error("DGR target external packet cap");
  x=dynamic_cast<GInterval*>(static_cast<ncl_online::Base*>(ptr));if(!x)throw std::invalid_argument("DGR interval observer only");
  U old_cache=checked(x->cache.named());U cap=std::min<U>(x->memory,U(W(total_cap)-ext));
  ncl_online::Restore restore(*x,cap);x->room();
  s.cache_evicted=old_cache-std::min<U>(old_cache,checked(x->cache.named()));
  s.resident_start=checked(x->named());s.base_named_start=x->m.named();
  if(W(s.resident_start)+s.base_named_start>cap)throw std::length_error("DGR target resident named cap");
  x->begin(seconds-elapsed(t));begun=true;
  auto*r=static_cast<const uint8_t*>(raw);auto*o=static_cast<R*>(targets);
  std::vector<frozen_context::LogSlot> none;frozen_context::Score telemetry;
  frozen_context::Log L(bits?bits:1,none,telemetry);
  U accum=0;if(bits)prefix[0]=0;
  try{
   for(U d=0;d<nd;d++){
    x->check();x->reset();
    for(U i=off[d];i<off[d+1];i++){
     x->check();auto q=Clock::now();R p=x->observe(r[i]);s.observe_seconds+=elapsed(q);
     ++s.committed;q=Clock::now();
     try{validate(p);}catch(...){s.reason=3;throw;}
     s.validation_seconds+=elapsed(q);
     // Successful observe committed its actual byte. Publish its
     // exact pre-byte interval before next possible deadline check.
     o[s.targets_written++]=p;
     if(bits&&!s.prefix_reason){
      q=Clock::now();++s.log_evals;
      try{accum=nll_upper(p,bits,L,accum);prefix[++s.prefix_rows]=accum;}
      catch(const std::overflow_error&){s.prefix_reason=1;}
      catch(...){s.prefix_reason=2;}
      s.log_seconds+=elapsed(q);
     }
     x->check();
    }
    ++s.docs_done;
   }
   x->check();
  }catch(...){if(!s.reason)s.reason=2;}
  s.resident_end=checked(x->named());s.base_named_end=x->m.named();
  // Keep complete only if all actual docs/rows and resource deadline.
  if(!s.reason&&(s.targets_written!=n||s.committed!=n||s.docs_done!=nd))s.reason=2;
  try{timecheck(t,seconds);}catch(...){if(!s.reason)s.reason=2;}
 }catch(...){if(!s.reason)s.reason=begun?2:1;}
 if(bits&&!s.prefix_reason&&s.prefix_rows!=n)s.prefix_reason=3;
 s.seconds=elapsed(t);*out=s;return 0;
}
} // namespace dgr_targets
