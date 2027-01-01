// Exact directed positive R32 raw graph gate point, source-only.
// All ratio boxes are fixed causal head trajectory; no source observer.
#include "ncl_online.cpp"

namespace raw_graph_gate {
using QI=frozen_context::QI;
struct Signed { U lo=0,hi=0,negative=0; };
struct Out { Signed raw_lo{},raw_hi{}; R pos{},neg{},curv{}; };
struct Stats { U requested=0,records=0,misses=0,events=0,complete=0,reason=0,log_calls=0,named_work_upper=0; double seconds=0; };
static_assert(sizeof(R)==32&&sizeof(Signed)==24&&sizeof(Out)==144&&sizeof(Stats)==72);

static Signed pack(QI x){
 W z=x<0?W(-(x+1))+1:W(x);return {U(z),U(z>>64),U(x<0)};
}
static void inc(QI& a,QI b,U n=1){
 QI q,z;if(__builtin_mul_overflow(b,QI(n),&q)||__builtin_add_overflow(a,q,&z))throw std::overflow_error("actual raw graph tick accumulator");a=z;
}
static S subtract(S a,S b,bool up){
 ks(a);ks(b);if(cmpS(a,b)<=0)return{};if(!b.m)return a;
 if(a.e<b.e)throw std::logic_error("actual aligned subtraction");
 U d=U(a.e-b.e),q=d>=64?0:b.m>>d;
 bool lost=d>=64?b.m!=0:d?((b.m&((U(1)<<d)-1))!=0):false;
 if(!up&&lost)++q;return ks(norm(W(a.m)-q,a.e,up));
}
static R diff(S a,S b){return kr({subtract(a,b,false),subtract(a,b,true)});}

static Out point(const R* rows,U n,U misses,U events,R reserve,R alpha,unsigned bits,U workcap,double seconds,Stats&st){
 if(bits<2||bits>55||!std::isfinite(seconds)||seconds<=0||n&&!rows||n!=events||misses>events||W(n)*sizeof(R)>SIZE_MAX)
  throw std::invalid_argument("actual complete ratio ABI");
 reserve=kr(reserve);alpha=kr(alpha);S o=one().lo;
 if(!reserve.lo.m||cmpS(reserve.hi,o)>0||cmpS(alpha.hi,o)>0)throw std::invalid_argument("actual strict reserve gate");
 R sum=kp(reserve,alpha);if(cmpS(sum.lo,o)>0||cmpS(sum.hi,o)<0)throw std::invalid_argument("actual complementary gate boxes");
 // Named arithmetic visits: record + 4 interval mul/add, 2
 // scalar subtractions, 2 interval divide/add, 2 signed sums,
 // plus slope/divide/square/curvature sum and <=4*bits log
 // squares. Miss aggregate uses no per-miss scan.
 W quote=W(n)*(1+4+2+2+3+2+4*bits)+(misses?1+2+1+2+4*bits:0);
 if(quote>workcap||quote>UINT64_MAX)throw std::length_error("actual raw graph point work cap");
 st.named_work_upper=U(quote);st.requested=n;st.misses=misses;st.events=events;
 auto start=Clock::now();frozen_context::Score S0{};std::vector<frozen_context::LogSlot> cache;frozen_context::Log log(bits,cache,S0);
 QI lo=0,hi=0;Out out;U actual_misses=0;
 if(misses){
  auto p=log.interval(reserve);inc(lo,p.first,misses);inc(hi,p.second,misses);
  out.neg=km(ncl_online::divR(one(),reserve),misses);out.curv=ki(misses);
 }
 for(U i=0;i<n;i++){
  frozen_context::timecheck(start,seconds);
  R r=kr(rows[i]);++st.records;
  if(!r.hi.m){++actual_misses;continue;}
  if(!r.lo.m)throw std::invalid_argument("actual unresolved positive-hit ratio");
  if(cmpS(r.lo,o)==0&&cmpS(r.hi,o)==0)continue; // true neutral incl inactive
  R q=kp(reserve,kt(alpha,r));auto p=log.interval(q);inc(lo,p.first);inc(hi,p.second);
  // Derivative of the UPPER envelope only: r.hi is an exact dyadic
  // endpoint. This concave function dominates actual source at ALL rates.
  S x=r.hi;R den=kp(reserve,kt(alpha,{x,x}));int sign=cmpS(x,o);
  if(sign){
   R d=sign>0?diff(x,o):diff(o,x);R z=ncl_online::divR(d,den);
   if(sign>0)out.pos=kp(out.pos,z);else out.neg=kp(out.neg,z);
   S c=sign>0?x:o;R v=ncl_online::divR(d,{c,c});
   // Global curvature lower for upper envelope, all a in [0,1].
   out.curv=kp(out.curv,kt(v,v));
  }
 }
 if(actual_misses!=misses)throw std::invalid_argument("actual aligned miss count");
 frozen_context::timecheck(start,seconds);out.raw_lo=pack(lo);out.raw_hi=pack(hi);
 st.log_calls=S0.log_calls;st.seconds=elapsed(start);st.complete=1;return out;
}
}
extern "C" int raw_graph_gate_point(const R*rows,U n,U misses,U events,R reserve,R alpha,unsigned bits,U workcap,double seconds,raw_graph_gate::Out*out,raw_graph_gate::Stats*receipt){
 using namespace raw_graph_gate;
 if(!out||!receipt)return 1;
 raw_graph_gate::Stats st{};auto start=Clock::now();
 try{raw_graph_gate::Out q=point(rows,n,misses,events,reserve,alpha,bits,workcap,seconds,st);*out=q;*receipt=st;return 0;}
 catch(const std::length_error&){st.reason=2;}
 catch(const std::overflow_error&){st.reason=3;}
 catch(const std::bad_alloc&){st.reason=4;}
 catch(...){st.reason=5;}
 st.complete=0;st.seconds=elapsed(start);*receipt=st;return int(st.reason);
}

