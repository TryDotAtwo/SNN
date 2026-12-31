// TMG1/TRG1 direct transformed deterministic provider, exact lazy
// immutable suffix descriptor. Original and transformed branches use
// absolute pending weights; no expanded transformed words/raw history.
#include "dgr_online.cpp"
namespace tmg_online {
using namespace dgr_online;
struct MapStats{ProviderStats provider;U map_cells=0,bitset_bytes=0,changed_queries=0,scan_steps=0,transformed_launches=0,transformed_pending=0,peak_pending=0,canonical_collapses=0,empty_resets=0;double map_prepare=0;};
static_assert(sizeof(MapStats)==256);
struct MapInterface{virtual ~MapInterface()=default;virtual MapStats map_stats()=0;};
struct ByteMap{
 const RecipeBank&B;std::array<uint8_t,256>M{};std::vector<U>bits;U cells=0;bool enabled=false;const Clock::time_point*clock=nullptr;const double*seconds=nullptr;MapStats ms{};
 ByteMap(const RecipeBank&b,const uint8_t*p,U n,bool active):B(b),enabled(active){
  if(n>512||n%2||n&&!p||bool(n)!=active)throw std::invalid_argument("TMG sparse map");
  for(unsigned c=0;c<256;c++)M[c]=uint8_t(c);int last=-1;
  for(U j=0;j<n;j+=2){unsigned a=p[j],c=p[j+1];if(int(a)<=last||a==c)throw std::invalid_argument("TMG canonical map");last=a;M[a]=uint8_t(c);++cells;}ms.map_cells=cells;
 }
 void bind(const Clock::time_point&t,const double&s){clock=&t;seconds=&s;}
 W named()const{return W(bits.capacity())*sizeof(U);}
 bool has(UI q)const{return (bits[q>>6]>>(q&63))&1;}
 void prepare(U cap,Clock::time_point t,double sec){
  if(!enabled)return;auto s=Clock::now();U n=checked((W(B.S.size())+63)/64);
  if(W(n)*sizeof(U)<=cap){
   try{bits.resize(n);}catch(const std::bad_alloc&){return;}
   if(named()>cap){std::vector<U>().swap(bits);return;}
   // Exact topological suffix OR, independent of actual raw stream.
   for(UI q=1;q<B.S.size();q++){
    auto c=B.first(q);if(M[c]!=c||has(B.tail(q)))bits[q>>6]|=U(1)<<(q&63);
    if((q&1023)==0)frozen_context::timecheck(t,sec);
   }
  }
  ms.bitset_bytes=checked(named());ms.map_prepare=elapsed(s);
 }
 bool changed(UI q){++ms.changed_queries;if(!enabled||!q)return false;if(!bits.empty())return has(q);
  // Exact no-bitset route; can cost up to current suffix length.
  while(q){++ms.scan_steps;if((ms.scan_steps&1023)==0&&clock)frozen_context::timecheck(*clock,*seconds);unsigned c=B.first(q);if(M[c]!=c)return true;q=B.tail(q);}return false;
 }
 // Every descriptor is (immutable original suffix ID, transform bit).
 // Once its residual bytes are all unchanged, drop the transform bit.
 // Equal descriptors imply equal output; distinct transformed suffixes
 // may still collide semantically, but no unsafe merge is attempted.
 U key(UI q,bool trans){if(!q)return 0;if(trans&&!changed(q)){trans=false;++ms.canonical_collapses;}return U(q)*2+trans;}
 UI q(U k)const{return UI(k>>1);}
 unsigned first(U k)const{unsigned c=B.first(q(k));return k&1?M[c]:c;}
 U tail(U k){return key(B.tail(q(k)),k&1);}
};
struct TP{U key;R unit;};struct TBig{U key;Big unit;};
struct TInterval:GInterval,MapInterface{
 ByteMap transform;R beta,lambda,tau;std::vector<TP>P0,P1;UI recipe=0;R normal{},modified{};bool active=false;
 TInterval(Model&m,const Program*p,U np,U wd,U dn,U dd,const uint8_t*a,U na,U tn,U td,U mem,U bits,U seed,double sec,U cache_bytes,bool scan):
  GInterval(m,p,np,wd,dn,dd,mem,bits,seed,sec,cache_bytes),transform(providers.bank,a,na,tn!=0),
  beta(divR(ki(p[0].odds),ki(wd))),lambda(divR(ki(dn),ki(dd))),tau(divR(ki(tn),ki(td))){
  if(!td)throw std::invalid_argument("TMG positive transform denominator");st.route=13;
  std::vector<RP>().swap(V0);std::vector<RP>().swap(V1);W max=W(providers.bank.maxword)*2,extra=max*2*sizeof(TP);
  if(m.named()+named()+extra>memory||extra>SIZE_MAX)throw std::length_error("TMG pending cap");P0.reserve(size_t(max));P1.reserve(size_t(max));room();
  transform.bind(start,budget);transform.prepare(scan?0:checked(W(memory)-m.named()-named()),start,budget);room();
 }
 W named()const override{return GInterval::named()+sizeof(TInterval)-sizeof(GInterval)+W(P0.capacity()+P1.capacity())*sizeof(TP)+transform.named();}
 bool neutralT()const{return !recipe&&P0.empty();}
 void queryT(){
  room();if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);corr.fill({});
  recipe=providers.T[0]->preview(state);++ps.launches;ps.offers+=bool(recipe);gs.available+=bool(recipe);
  common=total=A;active=false;normal=modified={};
  if(neutralT())common=total=one();
  else{
   if(recipe){active=transform.changed(recipe);R h=kp(lambda,kt(beta,tailprob(recipe,state)));R z=kp(kp(one(),h),active?tau:R{});
    common=divR(A,z);normal=kt(common,h);if(active){modified=kt(common,tau);++transform.ms.transformed_launches;}++gs.absolute_launches;}
   auto add0=[&](U k,R v){unsigned c=transform.first(k);corr[c]=kp(corr[c],v);used[c]=true;};
   if(recipe){add0(U(recipe)*2,normal);if(active)add0(U(recipe)*2+1,modified);}
   for(auto&x:P0){add0(x.key,x.unit);total=kp(total,x.unit);}
  }
  if(!common.lo.m||!total.lo.m)throw std::logic_error("TMG positive reserve");check();room();ready=true;st.query_seconds+=elapsed(t);
 }
 R numT(unsigned c){return kp(kt(bp(state,c),common),corr[c]);}
 R probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryT();return neutralT()?bp(state,c):frozen_context::proper(divR(numT(c),total));}
 int map()override{
  auto t=Clock::now();++st.greedy;queryT();int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}
  if(neutralT()){st.map_seconds+=elapsed(t);return q;}used[q]=true;
  if(m.named()+named()+256*sizeof(R)>memory){++st.unresolved;return -1;}
  std::array<R,256>x{};int best=-1;for(unsigned c=0;c<256;c++)if(used[c]){x[c]=numT(c);if(best<0||cmpS(x[c].lo,x[best].lo)>0)best=c;}
  for(unsigned c=0;c<256;c++)if(used[c]&&int(c)!=best){int z=cmpS(x[best].lo,x[c].hi);if(z<0||z==0&&best>int(c)){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}}
  st.map_seconds+=elapsed(t);return best;
 }
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c),a=kt(common,bp(state,c));P1.clear();
  auto use=[&](U k,R v){if(transform.first(k)!=c)return;U tail=transform.tail(k);if(!tail)a=kp(a,v);else P1.push_back({tail,v});};
  if(recipe){use(U(recipe)*2,normal);if(active)use(U(recipe)*2+1,modified);}for(auto&x:P0)use(x.key,x.unit);
  std::sort(P1.begin(),P1.end(),[](auto&a,auto&b){return a.key<b.key;});U end=0;
  for(auto&x:P1){if(end&&P1[end-1].key==x.key){P1[end-1].unit=kp(P1[end-1].unit,x.unit);++ps.merged;}else P1[end++]=x;}P1.resize(end);
  if(!a.lo.m)throw std::logic_error("TMG positive boundary");
  if(P1.empty())a=one();else{I shift=a.hi.e+63;for(auto&x:P1)shift=std::max<I>(shift,x.unit.hi.e+63);shiftR(a,shift);for(auto&x:P1)shiftR(x.unit,shift);}
  check();room();UI ns=next(state,c);providers.commit(state,c,ps);A=a;P0.swap(P1);state=ns;++st.bytes;ready=false;
  gs.empty_resets+=P0.empty();transform.ms.empty_resets+=P0.empty();ps.peak_pending=std::max<U>(ps.peak_pending,P0.size());transform.ms.peak_pending=ps.peak_pending;st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{GInterval::reset();P0.clear();P1.clear();recipe=0;active=false;}
 Stats stats()override{st.pending=P0.size();st.shadow=0;st.cache_route=3;st.cache_cells=cache.T.size();return ncl_online::Base::stats();}
 ProviderStats provider_stats()override{providers.stats(ps);ps.pending=P0.size();ps.cache_entries=cache.used;ps.cache_capacity=cache.T.size();ps.cache_named=checked(cache.named());ps.named=checked(named());return ps;}
 MapStats map_stats()override{transform.ms.provider=provider_stats();transform.ms.transformed_pending=0;for(auto&x:P0)transform.ms.transformed_pending+=x.key&1;return transform.ms;}
};
struct TExact:GExact,MapInterface{
 ByteMap transform;Rat beta,lambda,tau,h0=0,ht=0;std::vector<TBig>P0,P1;W limb=0;UI recipe=0;bool active=false;
 TExact(Model&m,const Program*p,U np,U wd,U dn,U dd,const uint8_t*a,U na,U tn,U td,U mem,U bits,U seed,double sec,bool scan):
  GExact(m,p,np,wd,dn,dd,mem,bits,seed,sec),transform(providers.bank,a,na,tn!=0),
  beta(Big(p[0].odds),Big(wd)),lambda(Big(dn),Big(dd)),tau(Big(tn),Big(td)){
  if(!td)throw std::invalid_argument("TMG positive transform denominator");beta.canonicalize();lambda.canonicalize();tau.canonicalize();good(beta);good(lambda);good(tau);st.route=14;
  std::vector<BP>().swap(V0);std::vector<BP>().swap(V1);extra_limb=0;
  W max=W(providers.bank.maxword)*2,extra=max*2*sizeof(TBig);limb=(max*2+32)*((W(bitcap)+7)/8*4+16);
  if(m.named()+named()+extra>memory||extra>SIZE_MAX)throw std::length_error("TMG exact pending cap");P0.reserve(size_t(max));P1.reserve(size_t(max));
  if(m.named()+named()>memory)throw std::length_error("TMG exact actual cap");
  transform.bind(start,budget);transform.prepare(scan?0:checked(W(memory)-m.named()-named()),start,budget);
 }
 W named()const override{return GExact::named()+sizeof(TExact)-sizeof(GExact)+W(P0.capacity()+P1.capacity())*sizeof(TBig)+transform.named()+limb;}
 bool neutralT()const{return !recipe&&P0.empty();}
 void queryT(){
  if(m.named()+named()>memory)throw std::length_error("TMG exact resident");if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);for(auto&x:corr)x=0;
  recipe=providers.T[0]->preview(state);++ps.launches;ps.offers+=bool(recipe);gs.available+=bool(recipe);active=false;h0=ht=0;common=total=Rat(A);
  if(neutralT())common=total=1;
  else{
   if(recipe){active=transform.changed(recipe);h0=add(lambda,mul(beta,tailprob(recipe,state)));ht=active?tau:Rat(0);Z=add(add(Rat(1),h0),ht);common=div(Rat(A),Z);++gs.absolute_launches;if(active)++transform.ms.transformed_launches;}
   auto add0=[&](U k,const Rat&v){unsigned c=transform.first(k);corr[c]=add(corr[c],v);used[c]=true;};
   if(recipe){add0(U(recipe)*2,mul(common,h0));if(active)add0(U(recipe)*2+1,mul(common,ht));}
   for(auto&x:P0){add0(x.key,Rat(x.unit));total=add(total,Rat(x.unit));}
  }
  if(common<=0||total<=0)throw std::logic_error("TMG exact reserve");check();ready=true;st.query_seconds+=elapsed(t);
 }
 Rat numT(unsigned c){return add(mul(bpq(state,c),common),corr[c]);}
 Rat exact_probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryT();return neutralT()?bpq(state,c):div(numT(c),total);}
 R probability(unsigned c)override{return rationalR(exact_probability(c));}
 int map()override{
  auto t=Clock::now();++st.greedy;queryT();int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}
  if(neutralT()){st.map_seconds+=elapsed(t);return q;}used[q]=true;int best=-1;Rat a=0;
  for(unsigned c=0;c<256;c++)if(used[c]){Rat z=numT(c);if(best<0||z>a){a=z;best=c;}}st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{
  auto t=Clock::now();++st.samples;queryT();if(neutralT()){unsigned c=m.sample(m.N[state].emit,rng);st.sample_seconds+=elapsed(t);return c;}
  U count=1;for(unsigned c=0;c<256;c++)count+=corr[c]>0;
  W scratch=W(count)*(sizeof(std::pair<unsigned,Rat>)+sizeof(Big)+3*((W(bitcap)+7)/8*4+16));
  if(m.named()+named()+scratch>memory)throw std::length_error("TMG sample payload");
  std::vector<std::pair<unsigned,Rat>>M;M.reserve(count);M.push_back({256,common});Big d=common.get_den();
  for(unsigned c=0;c<256;c++)if(corr[c]>0){Rat v=corr[c];Big z;mpz_lcm(z.get_mpz_t(),d.get_mpz_t(),v.get_den_mpz_t());guard(z);d=std::move(z);M.push_back({c,std::move(v)});}
  std::vector<Big>w;w.reserve(M.size());Big z=0;for(auto&x:M){Big a=goodB(x.second.get_num()*(d/x.second.get_den()));w.push_back(a);z=goodB(z+a);}
  Big r=draw(z);for(U j=0;j<w.size();j++){if(r<w[j]){st.sample_seconds+=elapsed(t);return M[j].first==256?m.sample(m.N[state].emit,rng):M[j].first;}r-=w[j];}throw std::logic_error("TMG sample");
 }
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c);P1.clear();
  auto persists=[&](U k){return transform.first(k)==c&&providers.bank.tail(transform.q(k));};
  bool live=recipe&&(persists(U(recipe)*2)||(active&&persists(U(recipe)*2+1)));for(auto&x:P0)live=live||persists(x.key);Big a=1;
  if(live){
   // Common exact integer absolute gauge for normalized coefficients
   // (1,h0=n0/d,ht=nt/d), byte probability b/e.
   Big d=1;mpz_lcm(d.get_mpz_t(),h0.get_den_mpz_t(),ht.get_den_mpz_t());guard(d);
   Big n0=goodB(h0.get_num()*(d/h0.get_den())),nt=goodB(ht.get_num()*(d/ht.get_den())),z=goodB(d+n0+nt);
   Rat b=bpq(state,c);Big e=b.get_den(),old=goodB(z*e);a=goodB(A*d*b.get_num());
   auto use=[&](U k,Big v){if(transform.first(k)!=c)return;U tail=transform.tail(k);if(!tail)a=goodB(a+v);else P1.push_back({tail,std::move(v)});};
   if(recipe){if(transform.first(U(recipe)*2)==c)use(U(recipe)*2,goodB(A*n0*e));if(active&&transform.first(U(recipe)*2+1)==c)use(U(recipe)*2+1,goodB(A*nt*e));}
   for(auto&x:P0)if(transform.first(x.key)==c)use(x.key,goodB(x.unit*old));
   std::sort(P1.begin(),P1.end(),[](auto&a,auto&b){return a.key<b.key;});U end=0;
   for(U j=0;j<P1.size();j++){auto&x=P1[j];if(end&&P1[end-1].key==x.key){P1[end-1].unit=goodB(P1[end-1].unit+x.unit);++ps.merged;}else{if(end!=j)P1[end]=std::move(x);++end;}}P1.resize(end);
   Big g=a;for(auto&x:P1)g=bgcd(g,x.unit);if(g<=0)throw std::logic_error("TMG exact gauge");a/=g;for(auto&x:P1)x.unit/=g;
  }
  check();UI ns=next(state,c);providers.commit(state,c,ps);A=std::move(a);P0.swap(P1);state=ns;++st.bytes;ready=false;
  if(P0.empty()){++gs.empty_resets;++transform.ms.empty_resets;}else ++gs.integer_updates;ps.peak_pending=std::max<U>(ps.peak_pending,P0.size());transform.ms.peak_pending=ps.peak_pending;st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{GExact::reset();P0.clear();P1.clear();recipe=0;active=false;}
 Stats stats()override{st.pending=P0.size();st.shadow=0;return ncl_online::Base::stats();}
 ProviderStats provider_stats()override{providers.stats(ps);ps.pending=P0.size();ps.named=checked(named());return ps;}
 MapStats map_stats()override{transform.ms.provider=provider_stats();transform.ms.transformed_pending=0;for(auto&x:P0)transform.ms.transformed_pending+=x.key&1;return transform.ms;}
};
extern "C" void*tmg_online_new(void*m,const Program*p,U np,U wd,U dn,U dd,const uint8_t*map,U na,U tn,U td,U memory,U bits,U seed,double seconds,U cache,int route,int scan,Stats*out,MapStats*ss,int*rc)noexcept{
 try{if(!m||!p||np!=1||!out||!ss||!rc||route<0||route>1||scan<0||scan>1||!wd||!dd||!td||W(sizeof(Program))+na>=memory)return nullptr;*rc=2;auto t=Clock::now();auto&M=*static_cast<Model*>(m);U cap=memory-sizeof(Program)-na;std::unique_ptr<ncl_online::Base>x;
  if(route)x=std::make_unique<TExact>(M,p,np,wd,dn,dd,map,na,tn,td,cap,bits,seed,seconds,scan);
  else x=std::make_unique<TInterval>(M,p,np,wd,dn,dd,map,na,tn,td,cap,bits,seed,seconds,cache,scan);
  frozen_context::timecheck(t,seconds);x->memory=memory;x->st.prepare=elapsed(t);*out=x->stats();auto*q=dynamic_cast<MapInterface*>(x.get());*ss=q->map_stats();ss->provider.prepare=elapsed(t);*rc=0;return x.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" int tmg_online_stats(void*p,MapStats*out)noexcept{try{auto*q=dynamic_cast<MapInterface*>(static_cast<ncl_online::Base*>(p));if(!q||!out)return 2;*out=q->map_stats();return 0;}catch(...){return 2;}}
} // namespace tmg_online

