// Exact source-only common simplex tangent over actual aligned R32 laws.
// Column0 is strongest old (ratio1) implicit. Numeric proposals external.
#include "raw_graph_gate_native.cpp"
namespace raw_graph_joint {
using raw_graph_gate::Signed;using raw_graph_gate::QI;
struct Receipt{ U records=0,columns=0,complete=0,reason=0,log_calls=0,named_work_upper=0; double seconds=0; };
static_assert(sizeof(Receipt)==56);
struct Out{Signed raw_lo{},raw_hi{};R maxgrad{};};
static_assert(sizeof(Out)==80);
static Out point(const R*const* X,const U* w,U N,U K,unsigned bits,U workcap,double seconds,Receipt&st){
 if(!X||!w||!N||!K||K==UINT64_MAX||W(N)*sizeof(R)>SIZE_MAX||W(K+1)*sizeof(R)>SIZE_MAX||W(K)*sizeof(void*)>SIZE_MAX||!w[0]||bits<2||bits>55||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("actual joint source contract");
 U denom=0;for(U j=0;j<=K;j++){if(__builtin_add_overflow(denom,w[j],&denom))throw std::overflow_error("actual ticket sum");if(j&&!X[j-1])throw std::invalid_argument("actual complete aligned column");}
 // Per record, exact two positive mixtures and all gradient ratios;
 // named visit envelope, not FLOP or hardware speed claim.
 W quote=W(N)*(W(K+1)*12+4*bits+8);if(quote>workcap||quote>UINT64_MAX)throw std::length_error("actual source joint arithmetic quote");
 st.named_work_upper=U(quote);st.columns=K;auto t=Clock::now();
 frozen_context::Score S0{};std::vector<frozen_context::LogSlot> cache;frozen_context::Log log(bits,cache,S0);
 std::vector<R> grad(K+1);std::vector<R> row(K+1);row[0]=one();QI lo=0,hi=0;R maxgrad{};
 for(U i=0;i<N;i++){
   frozen_context::timecheck(t,seconds);R q=rat(one(),w[0],denom),env=q;
   for(U j=1;j<=K;j++){
      R z=kr(X[j-1][i]);if(!z.lo.m&&z.hi.m)throw std::invalid_argument("actual positive ratio enclosure");row[j]=z;
      if(w[j]){q=kp(q,rat(z,w[j],denom));env=kp(env,rat({z.hi,z.hi},w[j],denom));}
   }
   if(!q.lo.m||!env.lo.m)throw std::logic_error("actual positive old reserve");
   auto a=log.interval(kr({q.lo,env.hi}));raw_graph_gate::inc(lo,a.first);raw_graph_gate::inc(hi,a.second);
   for(U j=0;j<=K;j++){
      S z=row[j].hi;if(!z.m)continue;
      R g=ncl_online::divR({z,z},env);grad[j]=kp(grad[j],g);
   }
   ++st.records;
 }
 for(auto q:grad)if(cmpS(q.hi,maxgrad.hi)>0)maxgrad=q;
 st.log_calls=S0.log_calls;st.seconds=elapsed(t);st.complete=1;
 return {raw_graph_gate::pack(lo),raw_graph_gate::pack(hi),maxgrad};
}
}
extern "C" int raw_graph_joint_point(const R*const* X,const U*w,U N,U K,unsigned bits,U workcap,double seconds,raw_graph_joint::Out*out,raw_graph_joint::Receipt*receipt){
 if(!out||!receipt)return 1;raw_graph_joint::Receipt st{};auto t=Clock::now();
 try{auto q=raw_graph_joint::point(X,w,N,K,bits,workcap,seconds,st);*out=q;*receipt=st;return 0;}
 catch(const std::length_error&){st.reason=2;}catch(const std::overflow_error&){st.reason=3;}catch(const std::bad_alloc&){st.reason=4;}catch(...){st.reason=5;}
 st.complete=0;st.seconds=elapsed(t);*receipt=st;return int(st.reason);
}
