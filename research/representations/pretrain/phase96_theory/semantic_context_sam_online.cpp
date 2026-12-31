// Online RKT1 arbitrary preceding-byte kernel, compact SAM + exact
// batch snapshot consumer. Existing trie observer remains a fallback.
#include "semantic_context_directional_online.cpp"
#include "sam_causal.hpp"
#include "sam_snapshot_batch.cpp"
struct MSStats{
 U bytes=0,queries=0,ambiguous=0,peak_copy=0,flag_bits=0,named=0,sam_payload=0,sam_states=0,sam_edges=0,euler_tokens=0,
   clones=0,transition_steps=0,redirect_steps=0,run_visits=0,edge_checks=0,euler_rank_visits=0,euler_prefix_visits=0,euler_insert_visits=0,
   ppm_used=0,ppm_dropped=0,direct_snapshots=0,direct_recent_visits=0,batch_calls=0,batch_requests=0,batch_unique=0,batch_states=0,
   batch_direct=0,batch_sorted=0,batch_wavelet=0,batch_cap_fallbacks=0,batch_route_direct=0,batch_named_peak=0,batch_recent_visits=0,batch_wavelet_queries=0,failed=0;
 double batch_prepare=0,batch_query=0;
};
struct MSBase{
 virtual ~MSBase()=default;
 virtual std::array<R,256> weights()=0;virtual int greedy()=0;virtual R observe(unsigned)=0;
 virtual std::pair<R,R>mass()const=0;virtual MSStats stats()const=0;
 virtual void poison()=0;
};
struct MSReq{W weight;UI v,m,r,target;};
struct MSTarget{UI age;unsigned byte;MKCF x{};};
struct MSRefuse:std::length_error{using std::length_error::length_error;};
struct MSDirect{};
static_assert(sizeof(MSReq)==32);
template<class Flag>struct MSLive:MSBase{
 MKRows M;U H,L,mem;kat_sam::Index<Flag>S0;std::vector<R>P,Qp;
 R A=one(),T=one();MSStats st;bool failed=false;int mode,snapshot_route;
 static W scratch(){return sizeof(std::array<R,256>)+sizeof(std::array<U,256>)+sizeof(std::array<bool,256>)+64*sizeof(std::pair<UI,UI>);}
 static U source_mem(const MKRows&M,U L,U memory){
  W z=M.payload()+W(L+1)*2*sizeof(R)+scratch();if(z>=memory)throw MSRefuse("SAM observer base payload");return U(W(memory)-z);
 }
 static U physical(const MKRows&M,U h){return std::max(std::min(h,M.B.K),std::min(h,M.B.D+1));}
 MSLive(std::string z,const U*o,U n,const MKEntry*r,U h,U memory,int mode,int route):
 M(std::move(z),o,n,r),H(h),L(MKObserver::extent(M.B,h,memory)),mem(memory),
 S0(h,M.B.K,physical(M,h),M.B.D,M.B.arena/sizeof(PRec),source_mem(M,L,memory)),
 P(L+1),Qp(L+1),mode(mode),snapshot_route(route){
  if(mode<0||mode>2||route<0||route>3)throw std::invalid_argument("SAM batch route");
  st.flag_bits=std::numeric_limits<Flag>::digits;check();
 }
 U t()const{return S0.raw.size();}
 W resident()const{return W(S0.payload())+M.payload()+W(P.capacity()+Qp.capacity())*sizeof(R)+scratch();}
 void check(){if(failed||S0.failed||t()>=H)throw std::length_error("SAM observer horizon/session");W z=resident();if(z>mem)throw MSRefuse("SAM observer cap");st.named=std::max(st.named,checked(z));}
 unsigned query(U age)const{if(age>=t())throw std::runtime_error("SAM query byte");return S0.raw[t()-age-1];}
 template<class Fn>void ages(Fn f){if(t()&&M.B.b)f(U(0));for(U l=1;l<L&&l<t();l++)if(P[l].hi.m)f(l);}
 R literal(){return t()&&M.B.b?kg(A,M.B.a,M.B.T):A;}
 R copy(const MKInt&d){return t()&&M.B.b?mkdivide(kg(A,M.B.b,M.B.T),d):R{};}
 // Original logical PPM-C exclusion. Bound counts once per row; the
 // source's length-specific admission flags retain exact old semantics.
 std::array<R,256> ppm(unsigned only=256){
  std::array<R,256>Z{};std::array<bool,256>E{};std::vector<std::pair<UI,UI>>rows;rows.reserve(std::min<U>(t(),M.B.D)+1);
  S0.ppm_contexts([&](UI j,UI v){rows.push_back({j,v});});U available=256;R q=one();
  for(auto i=rows.rbegin();i!=rows.rend();++i){
   std::array<U,256>c{};U n=0,d=0;S0.ppm_items(i->first,i->second,[&](unsigned y,U v){if(!E[y]){c[y]=v;n+=v;d++;}});
   if(!d)continue;U den=n+(d==available?0:d);
   if(only<256&&c[only]){Z[only]=rat(q,c[only],den);return Z;}
   if(only==256)for(unsigned y=0;y<256;y++)if(c[y])Z[y]=rat(q,c[y],den);
   if(d==available){if(only<256)throw std::runtime_error("SAM PPM unseen impossible");return Z;}
   q=rat(q,d,den);available-=d;for(unsigned y=0;y<256;y++)if(c[y])E[y]=true;
  }
  if(!available)throw std::runtime_error("SAM PPM reserve");
  if(only<256){if(E[only])throw std::runtime_error("SAM PPM excluded target");Z[only]=rat(q,1,available);}
  else for(unsigned y=0;y<256;y++)if(!E[y])Z[y]=rat(q,1,available);return Z;
 }
 template<class Fn>void denominator_reqs(Fn f){
  if(!t()||!M.B.b)return;unsigned q=query(0);
  for(U j=M.off[q];j<M.off[q+1];j++){UI v=S0.go(0,unsigned(M.E[j].donor));if(v)f(v,UI(t()-1),UI(1),M.E[j].weight());}
 }
 template<class Fn>void target_reqs(U age,UI v,Fn f){
  UI m=UI(t()-age),r=UI(age+1);f(v,m,r,W(1));
  unsigned q=query(age);S0.preceding(v,r,[&](unsigned d,UI u){W w=M.lookup(q,d);if(w)f(u,m,r,w);});
 }
 template<class Fn>void targets(unsigned only,Fn f){
  ages([&](U age){if(only<256){UI v=S0.go(S0.suffix(UI(age)),only);if(v)f(age,only,v);}
   else S0.outgoing(UI(age),[&](unsigned c,UI v){f(age,c,v);});});
 }
 MKInt denom_direct(){
  MKInt d(t()&&M.B.b?intervals(t(),M.B.K):0);
  denominator_reqs([&](UI v,UI m,UI r,W w){auto q=S0.snapshot(v,m,r);d.addmul(w,q.total);});
  return d;
 }
 MKCF direct(U age,UI v){
  MKCF z;target_reqs(age,v,[&](UI u,UI m,UI r,W w){auto c=S0.snapshot(u,m,r);z.count.addmul(w,c.count);z.total.addmul(w,c.total);});
  return z;
 }
 struct Eval{MKInt den;std::vector<MSTarget>T;};
  void peak(W x){st.batch_named_peak=std::max(st.batch_named_peak,checked(x));st.named=std::max(st.named,checked(resident()+x));}
 template<class X>void grow(std::vector<X>&v,W other,W available){
  if(v.size()<v.capacity())return;U n=v.size()+1;W cap=std::max<W>(n,v.capacity()?W(2)*v.capacity():1);
  if(other+(cap+v.capacity())*sizeof(X)>available||cap>SIZE_MAX)cap=n;
  if(other+(cap+v.capacity())*sizeof(X)>available)throw MSRefuse("SAM batch request scratch");
  U old=v.capacity();v.reserve(size_t(cap));W tmp=other+(W(old)+v.capacity())*sizeof(X);peak(tmp);
  if(tmp>available)throw MSRefuse("SAM actual batch capacity");
 }
 Eval batch(unsigned only){
  auto start=Clock::now();W avail=W(mem)-resident();Eval e;e.den=MKInt(t()&&M.B.b?intervals(t(),M.B.K):0);
  std::vector<MSReq>req;
  auto put=[&](UI v,UI m,UI r,W w,UI target){
   grow(req,W(e.T.capacity())*sizeof(MSTarget),avail);req.push_back({w,v,m,r,target});
  };
  denominator_reqs([&](UI v,UI m,UI r,W w){put(v,m,r,w,UINT32_MAX);});
  targets(only,[&](U age,unsigned c,UI v){
   if(e.T.size()>=UINT32_MAX)throw MSRefuse("SAM batch target index");
   grow(e.T,W(req.capacity())*sizeof(MSReq),avail);UI k=e.T.size();e.T.push_back({UI(age),c,{}});
   target_reqs(age,v,[&](UI u,UI m,UI r,W w){put(u,m,r,w,k);});
  });
  inc_stats(st.batch_requests,req.size());
  if(req.empty())return e;
  auto key=[](const MSReq&a,const MSReq&b){if(a.v!=b.v)return a.v<b.v;if(a.m!=b.m)return a.m<b.m;return a.r<b.r;};
  auto eq=[&](const MSReq&a,const MSReq&b){return !key(a,b)&&!key(b,a);};
  std::sort(req.begin(),req.end(),key);
  U V=0,Q=0;for(U j=0;j<req.size();j++){if(!j||req[j].v!=req[j-1].v)++V;if(!j||!eq(req[j],req[j-1]))++Q;}
  if(V>UINT32_MAX)throw MSRefuse("SAM batch state IDs");
  // Exact source-specific structural selection. Direct bound work
  // costs at most 4*AVL height visits per query; sorted grouping is
  // charged rather than treating the packet as free. No wall claim.
  U h=S0.euler.height(S0.euler.root),Rr=S0.nrecent;
  W dwork=W(req.size())*(W(Rr)+4*h);
  W bwork=W(2)*req.size()*kat_batch::bits(req.size())+W(V)*4*h+W(Q)*Rr;
  W bw=W(2)*req.size()*kat_batch::bits(req.size())+W(V)*4*h+W(4)*Rr*kat_batch::bits(Rr)+W(2)*(V+Q)*kat_batch::bits(Rr);
  if(mode==0&&std::min(bwork,bw)>=dwork)throw MSDirect{};
  W ext=W(req.capacity())*sizeof(MSReq)+W(e.T.capacity())*sizeof(MSTarget);
  W pack=W(Rr)*8+W(V)*sizeof(kat_batch::SBState)+W(Q)*(sizeof(kat_batch::SBQuery)+sizeof(kat_batch::SBOut));
  if(ext+pack>avail||ext+pack>SIZE_MAX)throw MSRefuse("SAM batch packet payload");
  std::vector<kat_batch::SBState>bs;bs.reserve(V);std::vector<kat_batch::SBQuery>bq;bq.reserve(Q);std::vector<kat_batch::SBOut>out(Q);
  std::vector<U>ranks(Rr);W actualpack=W(ranks.capacity())*8+W(bs.capacity())*sizeof(kat_batch::SBState)+W(bq.capacity())*sizeof(kat_batch::SBQuery)+W(out.capacity())*sizeof(kat_batch::SBOut);
  peak(ext+actualpack);if(ext+actualpack>avail)throw MSRefuse("SAM actual packet capacity");S0.rank_recent();
  for(UI k=0;k<S0.nrecent;k++){auto r=S0.recent[(S0.first+k)%S0.recent.size()];ranks[t()-r.end]=r.rank;}
  for(U j=0;j<req.size();j++){
   auto q=req[j];if(!j||q.v!=req[j-1].v){auto x=S0.bound(q.v);bs.push_back({x.lo,U(x.hi)+1,x.count});}
   if(!j||!eq(q,req[j-1]))bq.push_back({UI(bs.size()-1),q.m,q.r});
  }
  double prep=elapsed(start);kat_batch::SBStats x;
  try{x=kat_batch::run(t(),M.B.K,ranks.data(),Rr,bs.data(),V,bq.data(),Q,U(avail-ext-(actualpack-pack)),std::numeric_limits<double>::infinity(),snapshot_route,out.data());}
  catch(const std::length_error&){throw MSRefuse("SAM exact batch backend cap");}
  st.batch_prepare+=prep;inc_stats(st.batch_calls);inc_stats(st.batch_unique,Q);inc_stats(st.batch_states,V);
  if(x.route==1)inc_stats(st.batch_direct);else if(x.route==2)inc_stats(st.batch_sorted);else if(x.route==3)inc_stats(st.batch_wavelet);
  st.batch_named_peak=std::max(st.batch_named_peak,checked(ext+x.named_peak+actualpack-pack));st.named=std::max(st.named,checked(resident()+ext+x.named_peak+actualpack-pack));
  inc_stats(st.batch_recent_visits,x.direct_visits+x.slice_visits);inc_stats(st.batch_wavelet_queries,x.wavelet_queries);st.batch_query+=x.total_seconds;
  U k=0;for(U j=0;j<req.size();j++){
   if(j&&!eq(req[j],req[j-1]))++k;auto r=req[j];auto a=out[k];
   if(r.target==UINT32_MAX)e.den.addmul(r.weight,a.total);
   else {auto&z=e.T[r.target].x;z.count.addmul(r.weight,a.count);z.total.addmul(r.weight,a.total);}
  }return e;
 }
 static void inc_stats(U&v,U n=1){v=checked(W(v)+n);}
 template<class Fn>void consume(unsigned only,Fn f){
  if(mode!=1){
   auto start=Clock::now();try{
    auto q=batch(only);R v=copy(q.den);for(auto&z:q.T)f(z.age,z.byte,z.x,z.age?P[z.age]:v);return;
   }catch(const MSDirect&){inc_stats(st.batch_route_direct);st.batch_prepare+=elapsed(start);}
   catch(const MSRefuse&){inc_stats(st.batch_cap_fallbacks);st.batch_prepare+=elapsed(start);}
  }
  R v=copy(denom_direct());targets(only,[&](U age,unsigned c,UI x){f(age,c,direct(age,x),age?P[age]:v);});
 }
 std::array<R,256> weights()override{
  check();auto z=ppm();R a=literal();for(auto&x:z)x=kt(x,a);
  consume(256,[&](U,unsigned c,const MKCF&x,R v){if(!x.total.zero())z[c]=kp(z[c],mkmultiply(v,x.total));});
  inc_stats(st.queries);return z;
 }
 int greedy()override{auto z=weights();unsigned best=0;for(unsigned c=1;c<256;c++)if(cmpS(z[c].lo,z[best].lo)>0)best=c;
  for(unsigned c=0;c<256;c++)if(c!=best&&cmpS(z[best].lo,z[c].hi)<=0){inc_stats(st.ambiguous);return -1;}return int(best);}
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("SAM byte");check();R a=kt(literal(),ppm(c)[c]),z=a;std::fill(Qp.begin(),Qp.end(),R{});U active=0;
  consume(c,[&](U age,unsigned,const MKCF&x,R v){
   if(x.total.less(x.count))throw std::runtime_error("SAM strict donor count");
   if(!x.count.zero())a=kp(a,mkmultiply(v,x.count));if(!x.total.zero())z=kp(z,mkmultiply(v,x.total));
   if(x.count.less(x.total)){if(age+1>=L)throw std::runtime_error("SAM pending extent");Qp[age+1]=v;active++;}
  });
  R p=kr(probRatio(kr(z),kr(T)));A=a;T=z;P.swap(Qp);S0.append(c);st.peak_copy=std::max(st.peak_copy,active);return p;
 }
 std::pair<R,R>mass()const override{if(failed||S0.failed)throw std::runtime_error("SAM failed");return {A,T};}
 MSStats stats()const override{
  MSStats x=st;x.bytes=t();x.sam_payload=S0.payload();x.sam_states=S0.S.size();x.sam_edges=S0.E.size();x.euler_tokens=S0.euler.N.size();
  x.clones=S0.clones;x.transition_steps=S0.transition_steps;x.redirect_steps=S0.redirect_steps;x.run_visits=S0.run_visits;x.edge_checks=S0.edge_checks;
  x.euler_rank_visits=S0.euler.rank_visits;x.euler_prefix_visits=S0.euler.prefix_visits;x.euler_insert_visits=S0.euler.ins_visits;
  x.ppm_used=S0.used;x.ppm_dropped=S0.dropped;x.direct_snapshots=S0.snapshots;x.direct_recent_visits=S0.recent_visits;x.failed=U(failed||S0.failed);return x;
 }
 void poison()override{failed=true;}
};
extern "C" void* mk_sam_new(const void*z,U n,const U*off,U ne,const MKEntry*e,U H,U memory,int mode,int route,int*rc)noexcept{
 try{
  if(!z||!rc||n>SIZE_MAX)return nullptr;*rc=2;
  if(!H||H>(UINT32_MAX-4)/4||ne>65536||W(n)+W(ne)*sizeof(MKEntry)+257*sizeof(U)>memory)return nullptr;
  std::string base((const char*)z,size_t(n));auto m=Param::parse(base);U d=std::min(H,m.D);std::unique_ptr<MSBase>p;
  if(d+1<8)p=std::make_unique<MSLive<uint8_t>>(std::move(base),off,ne,e,H,memory,mode,route);
  else if(d+1<16)p=std::make_unique<MSLive<uint16_t>>(std::move(base),off,ne,e,H,memory,mode,route);
  else if(d+1<32)p=std::make_unique<MSLive<uint32_t>>(std::move(base),off,ne,e,H,memory,mode,route);
  else if(d+1<64)p=std::make_unique<MSLive<uint64_t>>(std::move(base),off,ne,e,H,memory,mode,route);
  else return nullptr;
  *rc=0;return p.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void mk_sam_free(void*p)noexcept{delete static_cast<MSBase*>(p);}
extern "C" int mk_sam_weights(void*p,R*out)noexcept{try{auto z=static_cast<MSBase*>(p)->weights();std::copy(z.begin(),z.end(),out);return 0;}catch(...){if(p)static_cast<MSBase*>(p)->poison();return 2;}}
extern "C" int mk_sam_greedy(void*p,int*out)noexcept{try{*out=static_cast<MSBase*>(p)->greedy();return 0;}catch(...){if(p)static_cast<MSBase*>(p)->poison();return 2;}}
extern "C" int mk_sam_observe(void*p,unsigned c,R*out)noexcept{try{*out=static_cast<MSBase*>(p)->observe(c);return 0;}catch(...){if(p)static_cast<MSBase*>(p)->poison();return 2;}}
extern "C" int mk_sam_mass(void*p,R*out)noexcept{try{auto z=static_cast<MSBase*>(p)->mass();out[0]=z.first;out[1]=z.second;return 0;}catch(...){return 2;}}
extern "C" int mk_sam_stats(void*p,MSStats*out)noexcept{try{*out=static_cast<MSBase*>(p)->stats();return 0;}catch(...){return 2;}}
