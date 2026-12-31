// DGR1 direct+relative deterministic causal provider.
// The two arms have the SAME immutable output and no effects: add
// their absolute masses at launch, then merge equal residual suffixes.
// Old pending words need no hypothetical future base evaluations.
#include "dpr_online.cpp"
namespace dgr_online {
using namespace dpr_online;
struct GStats{
 ProviderStats provider;U available=0,absolute_launches=0,empty_resets=0,integer_updates=0,exact_peak_bits=0;
};
static_assert(sizeof(GStats)==216);
struct GInterface{virtual ~GInterface()=default;virtual GStats gauge_stats()=0;};
struct GInterval:DynamicInterval,GInterface{
 W V,U0,J;UI recipe=0;R newmass{};GStats gs{};
 GInterval(Model&m,const Program*p,U np,U wd,U dn,U dd,U mem,U bits,U seed,double sec,U cache_bytes):
  DynamicInterval(m,p,np,wd,mem,bits,seed,sec,cache_bytes),V(W(wd)*dd),U0(W(p[0].odds)*dd),J(W(dn)*wd){
  if(np!=1||!dd)throw std::invalid_argument("DGR scalar topology");st.route=11;room();
 }
 W named()const override{return DynamicInterval::named()+sizeof(GInterval)-sizeof(DynamicInterval);}
 void room(){
  W fixed=m.named()+named()-cache.named();if(fixed>memory)throw std::length_error("DGR resident cap");
  if(fixed+cache.named()>memory){std::vector<Entry>().swap(cache.T);cache.used=0;}
  cache.cap=checked(std::min<W>(cache_ceiling,W(memory)-fixed));
 }
 bool neutral()const{return !recipe&&V0.empty();}
 void queryG(){
  room();if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);corr.fill({});
  recipe=providers.T[0]->preview(state);++ps.launches;ps.offers+=bool(recipe);gs.available+=bool(recipe);
  common=A;newmass={};total=A;
  if(neutral()){common=total=one();}
  else {
   if(recipe){
    R h=kp(ki(J),km(tailprob(recipe,state),U0)),Z=kp(ki(V),h);
    R u=divR(A,Z);common=km(u,V);newmass=kt(u,h);++gs.absolute_launches;
   }
   auto add0=[&](UI q,R v){unsigned c=providers.bank.first(q);corr[c]=kp(corr[c],v);used[c]=true;};
   if(recipe)add0(recipe,newmass);
   // Total before launch is exactly A + old pending. It does not
   // inherit interval error from recomputing a normalized new launch.
   for(auto&x:V0){add0(x.q,x.unit);total=kp(total,x.unit);}
  }
  if(!common.lo.m||!total.lo.m)throw std::logic_error("DGR positive reserve");
  check();room();ready=true;st.query_seconds+=elapsed(t);
 }
 R num(unsigned c){return kp(kt(bp(state,c),common),corr[c]);}
 R probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryG();if(neutral())return bp(state,c);return frozen_context::proper(divR(num(c),total));}
 int map()override{
  auto t=Clock::now();++st.greedy;queryG();int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}
  if(neutral()){st.map_seconds+=elapsed(t);return q;}used[q]=true;
  if(m.named()+named()+256*sizeof(R)>memory){++st.unresolved;return -1;}
  std::array<R,256>x{};int best=-1;
  for(unsigned c=0;c<256;c++)if(used[c]){x[c]=num(c);if(best<0||cmpS(x[c].lo,x[best].lo)>0)best=c;}
  for(unsigned c=0;c<256;c++)if(used[c]&&int(c)!=best){int v=cmpS(x[best].lo,x[c].hi);if(v<0||v==0&&best>int(c)){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}}
  st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{throw std::invalid_argument("DGR exact sampling requires exact route");}
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c),a{};V1.clear();auto&B=providers.bank;
  R lit=kt(common,bp(state,c));a=lit;
  auto use=[&](UI q,R v){if(B.first(q)!=c)return;UI k=B.tail(q);if(!k)a=kp(a,v);else V1.push_back({k,v});};
  if(recipe)use(recipe,newmass);for(auto&x:V0)use(x.q,x.unit);
  std::sort(V1.begin(),V1.end(),[](auto&a,auto&b){return a.q<b.q;});U end=0;
  for(auto&x:V1){if(end&&V1[end-1].q==x.q){V1[end-1].unit=kp(V1[end-1].unit,x.unit);++ps.merged;}else V1[end++]=x;}V1.resize(end);
  if(!a.lo.m)throw std::logic_error("DGR positive boundary");
  // Common exact power-of-two gauge, largest live absolute component.
  // A sole boundary state has no uncertainty in its normalized mass.
  if(V1.empty())a=one();
  else {I shift=a.hi.e+63;for(auto&x:V1)shift=std::max<I>(shift,x.unit.hi.e+63);shiftR(a,shift);for(auto&x:V1)shiftR(x.unit,shift);}
  check();room();UI ns=next(state,c);providers.commit(state,c,ps);A=a;V0.swap(V1);state=ns;++st.bytes;ready=false;
  gs.empty_resets+=V0.empty();ps.peak_pending=std::max<U>(ps.peak_pending,V0.size());st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{DynamicInterval::reset();recipe=0;}
 GStats gauge_stats()override{gs.provider=provider_stats();return gs;}
};
struct GExact:DynamicExact,GInterface{
 W V,U0,J,limbs=0;UI recipe=0;Rat h=0,newmass=0;GStats gs{};
 GExact(Model&m,const Program*p,U np,U wd,U dn,U dd,U mem,U bits,U seed,double sec):
  DynamicExact(m,p,np,wd,mem,bits,seed,sec),V(W(wd)*dd),U0(W(p[0].odds)*dd),J(W(dn)*wd){
  if(np!=1||!dd)throw std::invalid_argument("DGR scalar topology");
  if(std::max({bitsW(V),bitsW(U0),bitsW(J)})>bitcap)throw std::length_error("DGR ticket bit cap");
  // Additional live h and newmass plus bounded exact temporary records.
  limbs=32*((W(bitcap)+7)/8*4+16);if(m.named()+named()>memory)throw std::length_error("DGR exact reserve");
  st.route=12;
 }
 W named()const override{return DynamicExact::named()+sizeof(GExact)-sizeof(DynamicExact)+limbs;}
 bool neutral()const{return !recipe&&V0.empty();}
 void queryG(){
  if(m.named()+named()>memory)throw std::length_error("DGR exact resident");if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);for(auto&x:corr)x=0;
  recipe=providers.T[0]->preview(state);++ps.launches;ps.offers+=bool(recipe);gs.available+=bool(recipe);
  h=newmass=0;common=total=Rat(A);
  if(neutral())common=total=1;
  else {
   if(recipe){h=add(Rat(big(J)),mul(Rat(big(U0)),tailprob(recipe,state)));Z=add(Rat(big(V)),h);launch=div(Rat(A),Z);common=mul(launch,Rat(big(V)));newmass=mul(launch,h);++gs.absolute_launches;}
   auto add0=[&](UI q,const Rat&v){unsigned c=providers.bank.first(q);corr[c]=add(corr[c],v);used[c]=true;};
   if(recipe)add0(recipe,newmass);for(auto&x:V0){add0(x.q,Rat(x.unit));total=add(total,Rat(x.unit));}
  }
  if(common<=0||total<=0)throw std::logic_error("DGR exact reserve");check();ready=true;st.query_seconds+=elapsed(t);
 }
 Rat num(unsigned c){return add(mul(bpq(state,c),common),corr[c]);}
 Rat exact_probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryG();if(neutral())return bpq(state,c);return div(num(c),total);}
 R probability(unsigned c)override{return rationalR(exact_probability(c));}
 int map()override{
  auto t=Clock::now();++st.greedy;queryG();int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}
  if(neutral()){st.map_seconds+=elapsed(t);return q;}used[q]=true;int best=-1;Rat a=0;
  for(unsigned c=0;c<256;c++)if(used[c]){Rat z=num(c);if(best<0||z>a){a=z;best=c;}}
  st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{
  auto t=Clock::now();++st.samples;queryG();if(neutral()){unsigned c=m.sample(m.N[state].emit,rng);st.sample_seconds+=elapsed(t);return c;}
  // One mixture draw, then exact base draw only if literal arm selected.
  U count=1;for(unsigned c=0;c<256;c++)count+=corr[c]>0;
  W scratch=W(count)*(sizeof(std::pair<unsigned,Rat>)+sizeof(Big)+3*((W(bitcap)+7)/8*4+16));
  if(m.named()+named()+scratch>memory)throw std::length_error("DGR sampling payload");
  std::vector<std::pair<unsigned,Rat>>M;M.reserve(count);M.push_back({256,common});Big d=common.get_den();
  for(unsigned c=0;c<256;c++)if(corr[c]>0){Rat v=corr[c];Big z;mpz_lcm(z.get_mpz_t(),d.get_mpz_t(),v.get_den_mpz_t());guard(z);d=std::move(z);M.push_back({c,std::move(v)});}
  std::vector<Big>w;w.reserve(M.size());Big z=0;for(auto&x:M){Big a=goodB(x.second.get_num()*(d/x.second.get_den()));w.push_back(a);z=goodB(z+a);}
  Big r=draw(z);for(U j=0;j<w.size();j++){if(r<w[j]){st.sample_seconds+=elapsed(t);return M[j].first==256?m.sample(m.N[state].emit,rng):M[j].first;}r-=w[j];}throw std::logic_error("DGR sample mass");
 }
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c);auto&B=providers.bank;V1.clear();
  bool persists=false;for(auto&x:V0)if(B.first(x.q)==c&&B.tail(x.q)){persists=true;break;}
  persists=persists||(recipe&&B.first(recipe)==c&&B.tail(recipe));Big a=1;
  if(persists){
   // For h=n/d and base p=b/e, multiply the whole absolute
   // posterior by (V*d+n)*e (or only e when no new provider).
   // Old pending: v*(V*d+n)*e; new pending: A*n*e;
   // literal boundary: A*V*d*b. All integer, one shared gcd.
   Rat b=bpq(state,c);Big z=1,u=0,old;
   if(recipe){Big hd=h.get_den(),hn=h.get_num();z=goodB(big(V)*hd+hn);u=goodB(A*hn*b.get_den());a=goodB(A*big(V)*hd*b.get_num());}
   else a=goodB(A*b.get_num());
   old=goodB(z*b.get_den());
   auto use=[&](UI q,Big v){UI k=B.tail(q);if(!k)a=goodB(a+v);else V1.push_back({k,std::move(v)});};
   if(recipe&&B.first(recipe)==c)use(recipe,std::move(u));for(auto&x:V0)if(B.first(x.q)==c)use(x.q,goodB(x.unit*old));
   std::sort(V1.begin(),V1.end(),[](auto&a,auto&b){return a.q<b.q;});U end=0;
   for(U j=0;j<V1.size();j++){auto&x=V1[j];if(end&&V1[end-1].q==x.q){V1[end-1].unit=goodB(V1[end-1].unit+x.unit);++ps.merged;}else{if(end!=j)V1[end]=std::move(x);++end;}}V1.resize(end);
   Big g=a;for(auto&x:V1)g=bgcd(g,x.unit);if(g<=0)throw std::logic_error("DGR exact gauge");a/=g;for(auto&x:V1)x.unit/=g;
  }
  check();UI ns=next(state,c);providers.commit(state,c,ps);A=std::move(a);V0.swap(V1);state=ns;++st.bytes;ready=false;
  if(V0.empty())++gs.empty_resets;else ++gs.integer_updates;
  ps.peak_pending=std::max<U>(ps.peak_pending,V0.size());st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{DynamicExact::reset();recipe=0;}
 GStats gauge_stats()override{gs.provider=provider_stats();gs.exact_peak_bits=st.exact_bits;return gs;}
};
extern "C" void*dgr_online_new(void*m,const Program*p,U np,U wd,U dn,U dd,U memory,U bits,U seed,double seconds,U cache,int route,Stats*out,GStats*ss,int*rc)noexcept{
 try{if(!m||!p||np!=1||!out||!ss||!rc||route<0||route>1||memory<=sizeof(Program))return nullptr;*rc=2;auto t=Clock::now();auto&M=*static_cast<Model*>(m);U cap=memory-sizeof(Program);std::unique_ptr<ncl_online::Base>x;
  if(route)x=std::make_unique<GExact>(M,p,np,wd,dn,dd,cap,bits,seed,seconds);
  else x=std::make_unique<GInterval>(M,p,np,wd,dn,dd,cap,bits,seed,seconds,cache);
  frozen_context::timecheck(t,seconds);x->memory=memory;x->st.prepare=elapsed(t);*out=x->stats();auto*q=dynamic_cast<GInterface*>(x.get());*ss=q->gauge_stats();ss->provider.prepare=elapsed(t);*rc=0;return x.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" int dgr_online_stats(void*p,GStats*out)noexcept{try{auto*q=dynamic_cast<GInterface*>(static_cast<ncl_online::Base*>(p));if(!q||!out)return 2;*out=q->gauge_stats();return 0;}catch(...){return 2;}}
} // namespace dgr_online

