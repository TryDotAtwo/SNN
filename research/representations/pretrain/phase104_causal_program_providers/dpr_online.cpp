// DPR1 causal dynamic provider, shared actual FNG dictionary trie,
// bounded latest-key trackers and immutable hash-consed suffix recipes.
// Reuses matched online FNG/NCL consumer ABI, no corpus/history retained.
#include "ncl_online_replay.cpp"
namespace dpr_online {
using namespace ncl_online;
struct Program{U id,odds;};
struct Recipe{UI tail=0,len=0;uint8_t byte=0;};
struct BuildRecipe{UI tail=0,first=0,next=0,len=0;uint8_t byte=0;};
struct ProviderStats{
 U suffix_nodes=0,recipe_words=0,original_bytes=0,maxword=0,key_slots=0,programs=0,active=0,peak_active=0,launches=0,offers=0,tracker_updates=0,retired=0,pending=0,peak_pending=0,merged=0,cache_entries=0,cache_capacity=0,provider_named=0,cache_named=0,named=0;
 double prepare=0,tracker_seconds=0;
};
static_assert(sizeof(ProviderStats)==176);
// Immutable recipe ABI: nonempty suffix ID, first byte, stable tail
// ID, length. Concrete bank builds from selected FNG trie, not raw.
struct RecipeBank{
 std::vector<Recipe>S;std::vector<UI>root;U maxword=0,words=0,original=0;
 explicit RecipeBank(Model&m,U memory){
  W n=m.N.size(),p=m.F.size(),chars=0;for(U j=1;j<p;j++)chars+=m.N[m.F[j].node].depth;
  W payload=(chars+1)*(sizeof(BuildRecipe)+sizeof(Recipe))+p*sizeof(UI)+n*(sizeof(UI)+sizeof(uint8_t));
  if(chars>=NIL||payload>memory||payload>SIZE_MAX)throw std::length_error("DPR recipe preparation");
  std::vector<UI>parent(size_t(n),0);std::vector<uint8_t>letter(size_t(n),0);
  for(UI v=0;v<m.N.size();v++)for(U k=m.N[v].first;k<U(m.N[v].first)+m.N[v].degree;k++){auto e=m.E[k];parent[e.dst]=v;letter[e.dst]=e.byte;}
  root.resize(size_t(p),0);std::vector<BuildRecipe>V;V.reserve(size_t(chars+1));V.emplace_back();
  for(UI j=1;j<m.F.size();j++){
   UI v=m.F[j].node,q=0;U l=m.N[v].depth;if(!l)continue;++words;original+=l;maxword=std::max(maxword,l);
   while(v){unsigned c=letter[v];UI z=V[q].first;while(z&&V[z].byte!=c)z=V[z].next;
    if(!z){if(V.size()>=NIL)throw std::length_error("DPR suffix ID");z=V.size();UI len=V[q].len+1;V.push_back({q,0,V[q].first,len,uint8_t(c)});V[q].first=z;}
    q=z;v=parent[v];
   }if(V[q].len!=l)throw std::logic_error("DPR recipe spelling");root[j]=q;
  }
  S.reserve(V.size());for(auto&x:V)S.push_back({x.tail,x.len,x.byte});
  if(named()+W(V.capacity())*sizeof(BuildRecipe)+W(parent.capacity())*sizeof(UI)+letter.capacity()>memory)throw std::length_error("DPR actual recipe cap");
 }
 W named()const{return W(S.capacity())*sizeof(Recipe)+W(root.capacity())*sizeof(UI);}
 unsigned first(UI q)const{return S[q].byte;}
 UI tail(UI q)const{return S[q].tail;}
 U length(UI q)const{return S[q].len;}
};
struct Arm{UI recipe;W coefficient;};
struct Slot{UI node=0,best=0,pos=NIL,epoch=0;};
struct Tracker{
 Model&m;const RecipeBank&B;U id,odds;UI epoch=1;std::vector<Slot>slot;std::vector<UI>active;
 Tracker(Model&model,const RecipeBank&bank,Program p,U cap):m(model),B(bank),id(p.id),odds(p.odds){
  U keys=id==0?m.N.size():m.F.size();if(id>1||!odds||keys>=NIL)throw std::invalid_argument("DPR program");
  W bytes=W(keys)*sizeof(Slot)+W(std::min(keys,B.maxword))*sizeof(UI);if(bytes>cap||bytes>SIZE_MAX)throw std::length_error("DPR key tracker cap");
  slot.resize(keys);active.reserve(std::min(keys,B.maxword));if(named()>cap)throw std::length_error("DPR actual tracker cap");
 }
 W named()const{return W(slot.capacity())*sizeof(Slot)+W(active.capacity())*sizeof(UI);}
 UI key(UI state)const noexcept{return id==0?state:m.N[state].emit;}
 UI preview(UI state)const noexcept{auto&x=slot[key(state)];return x.epoch==epoch?B.root[x.best]:0;}
 void reset()noexcept{active.clear();if(epoch==UINT32_MAX){for(auto&x:slot)x.epoch=0;epoch=1;}else ++epoch;}
 void retire(U j)noexcept{
  UI k=active[j],last=active.back();active[j]=last;slot[last].pos=UI(j);active.pop_back();slot[k].pos=NIL;
 }
 // No allocation after preparation: distinct live latest onsets have
 // distinct ages, every active age < maxword before new insertion.
 void commit(UI state,unsigned c,ProviderStats&st)noexcept{
  if(!B.maxword)return;UI k=key(state);auto&x=slot[k];
  if(x.epoch!=epoch){x={};x.epoch=epoch;}
  x.node=x.best=0;if(x.pos==NIL){x.pos=active.size();active.push_back(k);}
  for(U j=0;j<active.size();){
   auto&z=slot[active[j]];UI q=m.child(z.node,c);++st.tracker_updates;
   if(!q){retire(j);++st.retired;continue;}
   z.node=q;if(m.N[q].direct)z.best=m.N[q].direct;
   if(!m.N[q].degree){retire(j);++st.retired;continue;}++j;
  }
 }
};
// Generic deterministic public causal provider contract: preview returns
// immutable positive recipe arms, commit only from actual raw byte,
// reset document state, never mutate a still-pending recipe.
struct CausalProvider{
 virtual ~CausalProvider()=default;
 virtual U preview(UI,Arm*,U)const=0;
 virtual void commit(UI,unsigned,ProviderStats&)noexcept=0;
 virtual void reset()noexcept=0;
 virtual W named()const=0;
};
struct Recent: CausalProvider{
 RecipeBank bank;std::vector<std::unique_ptr<Tracker>>T;U count=0;
 Recent(Model&m,const Program*p,U n,U cap):bank(m,cap){
  if(!n||n>2||!p||bank.named()+W(n)*sizeof(void*)>cap)throw std::invalid_argument("DPR program menu");
  bool seen[2]={};T.reserve(n);
  for(U j=0;j<n;j++){if(p[j].id>1||seen[p[j].id]||!p[j].odds)throw std::invalid_argument("DPR canonical program");seen[p[j].id]=true;
   W used=named()+sizeof(Tracker);if(used>=cap)throw std::length_error("DPR provider cap");T.push_back(std::make_unique<Tracker>(m,bank,p[j],U(W(cap)-used)));
  }count=n;if(named()>cap)throw std::length_error("DPR actual provider cap");
 }
 W named()const override{W z=sizeof(Recent)+bank.named()+W(T.capacity())*sizeof(void*);for(auto&x:T)z+=sizeof(Tracker)+x->named();return z;}
 U preview(UI s,Arm*out,U cap)const override{
  if(cap<count||!out)throw std::length_error("DPR launch arm capacity");U n=0;for(auto&x:T){UI q=x->preview(s);if(!q)continue;U j=0;for(;j<n;j++)if(out[j].recipe==q)break;if(j<n)out[j].coefficient+=x->odds;else out[n++]={q,W(x->odds)};}return n;
 }
 void commit(UI s,unsigned c,ProviderStats&st)noexcept override{auto t=Clock::now();U n=0;for(auto&x:T){x->commit(s,c,st);n+=x->active.size();}st.peak_active=std::max(st.peak_active,n);st.tracker_seconds+=elapsed(t);}
 void reset()noexcept override{for(auto&x:T)x->reset();}
 void stats(ProviderStats&st)const{st.active=st.key_slots=0;for(auto&x:T){st.active+=x->active.size();st.key_slots+=x->slot.size();}st.provider_named=checked(named());st.suffix_nodes=bank.S.size();st.recipe_words=bank.words;st.original_bytes=bank.original;st.maxword=bank.maxword;st.programs=count;}
};
struct Entry{U key=UINT64_MAX;R value{};};
struct Cache{
 std::vector<Entry>T;U used=0;U cap=0;
 W named()const{return W(T.capacity())*sizeof(Entry);}
 static U index(U k,U n){return frozen_context::hash(k)&(n-1);}
 bool get(U k,R&v)const{
  if(T.empty())return false;U j=index(k,T.size());while(T[j].key!=UINT64_MAX){if(T[j].key==k){v=T[j].value;return true;}j=(j+1)&(T.size()-1);}return false;
 }
 static void insert(std::vector<Entry>&t,U k,R v){U j=index(k,t.size());while(t[j].key!=UINT64_MAX&&t[j].key!=k)j=(j+1)&(t.size()-1);t[j]={k,v};}
 void put(U k,R v){
  // Grow only on actual distinct visits. Equal empty/live capacity
  // ensures lookup ends. Failure to cache loses reuse, never a law.
  if(T.empty()||W(used+1)*2>T.size()){
   U n=T.empty()?2:checked(W(T.size())*2);
   if(W(n)*sizeof(Entry)+named()>cap||W(n)*sizeof(Entry)>SIZE_MAX)return;
   try{std::vector<Entry>t(size_t(n),Entry{});if(W(t.capacity())*sizeof(Entry)+named()>cap)return;
    for(auto&a:T)if(a.key!=UINT64_MAX)insert(t,a.key,a.value);T.swap(t);}catch(const std::bad_alloc&){return;}
  }
  insert(T,k,v);++used;
 }
};
struct RP{UI q;R unit;};struct BP{UI q;Big unit;};
struct TailFrame{U key;R probability;};
struct DInterface{virtual ~DInterface()=default;virtual ProviderStats provider_stats()=0;};
static const std::array<U,2>dummy={0,1};
struct DynamicInterval:Interval,DInterface{
 U den;Recent providers;Cache cache;U cache_ceiling=0;std::vector<RP>V0,V1;std::vector<TailFrame>path0;
 std::array<Arm,2>offer{};U n=0;ProviderStats ps{};
 DynamicInterval(Model&m,const Program*p,U np,U v,U mem,U bits,U seed,double sec,U cache_bytes):
  Interval(m,dummy.data(),1,1,nullptr,0,nullptr,0,false,mem,bits,seed,sec,0,0),den(v),
  providers(m,p,np,mem>m.named()+Interval::named()?U(W(mem)-m.named()-Interval::named()):0){
  if(!den)throw std::invalid_argument("DPR positive reserve");st.route=3;
  U max=checked(W(np)*providers.bank.maxword);W scratch=W(max)*2*sizeof(RP)+W(providers.bank.maxword)*sizeof(TailFrame);
  if(m.named()+named()+scratch>mem||scratch>SIZE_MAX)throw std::length_error("DPR interval pending cap");
  V0.reserve(max);V1.reserve(max);path0.reserve(providers.bank.maxword);
  if(m.named()+named()>mem)throw std::length_error("DPR actual interval cap");
  W avail=W(mem)-m.named()-named();cache_ceiling=cache.cap=checked(std::min<W>(avail,cache_bytes?W(cache_bytes):avail));
  st.nodes=providers.bank.S.size();st.words=providers.bank.words;reset();
 }
 W named()const override{return Interval::named()+W(sizeof(DynamicInterval)-sizeof(Interval))+providers.named()+cache.named()+W(V0.capacity()+V1.capacity())*sizeof(RP)+W(path0.capacity())*sizeof(TailFrame);}
 R tailprob(UI q,UI s){
  R z=one();path0.clear();auto&B=providers.bank;
  while(q){U k=checked(W(q)*m.N.size()+s);if(cache.get(k,z)){++st.cache_hits;break;}++st.cache_misses;++st.potential_edges;
   R p=bp(s,B.first(q));path0.push_back({k,p});s=next(s,B.first(q));q=B.tail(q);if((st.potential_edges&1023)==0)check();
  }
  if(!q)z=one();W fixed=m.named()+named()-cache.named();if(fixed>memory)throw std::length_error("DPR resident cache cap");cache.cap=checked(std::min<W>(cache_ceiling,W(memory)-fixed));
  for(auto i=path0.rbegin();i!=path0.rend();++i){z=kt(i->probability,z);cache.put(i->key,z);}return z;
 }
 void queryD(){
  if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);corr.fill({});n=providers.preview(state,offer.data(),offer.size());++ps.launches;ps.offers+=n;
  R Z=ki(den);for(U j=0;j<n;j++)Z=kp(Z,km(tailprob(offer[j].recipe,state),offer[j].coefficient));
  launch=divR(A,Z);common=km(launch,den);
  auto add=[&](UI q,R u){if(!u.hi.m)return;auto&B=providers.bank;unsigned c=B.first(q);R z=kt(u,tailprob(B.tail(q),next(state,c)));corr[c]=kp(corr[c],z);used[c]=true;};
  for(U j=0;j<n;j++)add(offer[j].recipe,km(launch,offer[j].coefficient));for(auto&x:V0)add(x.q,x.unit);
  total=common;for(unsigned c=0;c<256;c++)if(used[c])total=kp(total,kt(bp(state,c),corr[c]));
  if(!common.lo.m||!total.lo.m)throw std::logic_error("DPR singleton shadow");ready=true;st.query_seconds+=elapsed(t);check();
 }
 R probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryD();return frozen_context::proper(divR(kt(bp(state,c),kp(common,corr[c])),total));}
 int map()override{
  auto t=Clock::now();++st.greedy;int q=basemap();if(q<0){++st.unresolved;return -1;}queryD();used[q]=true;
  if(m.named()+named()+256*sizeof(R)>memory){++st.unresolved;return -1;}std::array<R,256>x{};int best=-1;
  for(unsigned c=0;c<256;c++)if(used[c]){x[c]=kt(bp(state,c),kp(common,corr[c]));if(best<0||cmpS(x[c].lo,x[best].lo)>0)best=c;}
  for(unsigned c=0;c<256;c++)if(used[c]&&int(c)!=best){int v=cmpS(x[best].lo,x[c].hi);if(v<0||v==0&&best>int(c)){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}}
  st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{throw std::invalid_argument("DPR exact sampling requires exact route");}
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c),a=common;V1.clear();auto&B=providers.bank;
  auto use=[&](UI q,R u){if(!u.hi.m||B.first(q)!=c)return;UI k=B.tail(q);if(!k)a=kp(a,u);else V1.push_back({k,u});};
  for(U j=0;j<n;j++)use(offer[j].recipe,km(launch,offer[j].coefficient));for(auto&x:V0)use(x.q,x.unit);
  std::sort(V1.begin(),V1.end(),[](auto&a,auto&b){return a.q<b.q;});U end=0;
  for(auto&x:V1){if(end&&V1[end-1].q==x.q){V1[end-1].unit=kp(V1[end-1].unit,x.unit);++ps.merged;}else V1[end++]=x;}V1.resize(end);
  R z=kp(common,corr[c]);I shift=z.hi.e+63;shiftR(a,shift);for(auto&x:V1)shiftR(x.unit,shift);
  check();UI ns=next(state,c);providers.commit(state,c,ps);A=a;V0.swap(V1);state=ns;++st.bytes;ready=false;ps.peak_pending=std::max<U>(ps.peak_pending,V0.size());st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{Interval::reset();providers.reset();V0.clear();n=0;}
 Stats stats()override{st.pending=V0.size();st.shadow=0;st.cache_route=3;st.cache_cells=cache.T.size();return ncl_online::Base::stats();}
 ProviderStats provider_stats()override{providers.stats(ps);ps.pending=V0.size();ps.cache_entries=cache.used;ps.cache_capacity=cache.T.size();ps.cache_named=checked(cache.named());ps.named=checked(named());return ps;}
};
struct DynamicExact:ncl_online::Exact,DInterface{
 U den;Recent providers;std::vector<BP>V0,V1;std::array<Arm,2>offer{};U n=0;ProviderStats ps{};W extra_limb=0;
 DynamicExact(Model&m,const Program*p,U np,U v,U mem,U bits,U seed,double sec):
  ncl_online::Exact(m,dummy.data(),1,1,nullptr,0,nullptr,0,false,mem,bits,seed,sec),den(v),
  providers(m,p,np,mem>m.named()+ncl_online::Exact::named()?U(W(mem)-m.named()-ncl_online::Exact::named()):0){
  if(!den)throw std::invalid_argument("DPR positive reserve");W coeff=0;for(U j=0;j<np;j++)coeff+=p[j].odds;if(bitsW(W(den))>bitcap||bitsW(coeff)>bitcap)throw std::length_error("DPR exact coefficient cap");st.route=4;U max=checked(W(np)*providers.bank.maxword);
  extra_limb=W(max)*2*((W(bitcap)+7)/8*4+16);W scratch=W(max)*2*sizeof(BP);
  if(m.named()+named()+scratch>mem||scratch>SIZE_MAX)throw std::length_error("DPR exact pending cap");
  V0.reserve(max);V1.reserve(max);st.nodes=providers.bank.S.size();st.words=providers.bank.words;reset();
 }
 W named()const override{return ncl_online::Exact::named()+W(sizeof(DynamicExact)-sizeof(ncl_online::Exact))+providers.named()+W(V0.capacity()+V1.capacity())*sizeof(BP)+extra_limb;}
 Rat tailprob(UI q,UI s){Rat z=1;auto&B=providers.bank;while(q){unsigned c=B.first(q);z=mul(z,bpq(s,c));s=next(s,c);q=B.tail(q);if((++st.potential_edges&255)==0)check();}return z;}
 void queryD(){
  if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);for(auto&x:corr)x=0;n=providers.preview(state,offer.data(),offer.size());++ps.launches;ps.offers+=n;
  Z=Rat(den);for(U j=0;j<n;j++)Z=add(Z,mul(Rat(big(offer[j].coefficient)),tailprob(offer[j].recipe,state)));
  launch=div(Rat(A),Z);common=mul(launch,Rat(den));
  auto add0=[&](UI q,const Rat&u){if(u==0)return;auto&B=providers.bank;unsigned c=B.first(q);corr[c]=add(corr[c],mul(u,tailprob(B.tail(q),next(state,c))));used[c]=true;};
  for(U j=0;j<n;j++)add0(offer[j].recipe,mul(launch,Rat(big(offer[j].coefficient))));for(auto&x:V0)add0(x.q,Rat(x.unit));
  total=common;for(unsigned c=0;c<256;c++)if(used[c])total=add(total,mul(bpq(state,c),corr[c]));
  if(common<=0||total<=0)throw std::logic_error("DPR exact singleton reserve");ready=true;st.query_seconds+=elapsed(t);check();
 }
 Rat exact_probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");queryD();return div(mul(bpq(state,c),add(common,corr[c])),total);}
 R probability(unsigned c)override{return rationalR(exact_probability(c));}
 int map()override{
  auto t=Clock::now();++st.greedy;int q=basemap();if(q<0){++st.unresolved;return -1;}queryD();used[q]=true;int best=-1;Rat a=0;
  for(unsigned c=0;c<256;c++)if(used[c]){Rat z=mul(bpq(state,c),add(common,corr[c]));if(best<0||z>a){a=z;best=c;}}
  st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{
  auto t=Clock::now();++st.samples;queryD();std::vector<std::pair<unsigned,Rat>>M;M.reserve(257);M.push_back({256,common});Big d=common.get_den();
  for(unsigned c=0;c<256;c++)if(corr[c]>0){Rat v=mul(bpq(state,c),corr[c]);Big h;mpz_lcm(h.get_mpz_t(),d.get_mpz_t(),v.get_den_mpz_t());guard(h);d=std::move(h);M.push_back({c,std::move(v)});}
  std::vector<Big>w;w.reserve(M.size());Big z=0;for(auto&x:M){Big a=goodB(x.second.get_num()*(d/x.second.get_den()));w.push_back(a);z=goodB(z+a);}
  Big r=draw(z);for(U j=0;j<w.size();j++){if(r<w[j]){st.sample_seconds+=elapsed(t);return M[j].first==256?m.sample(m.N[state].emit,rng):M[j].first;}r-=w[j];}throw std::logic_error("DPR sample mass");
 }
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c);Big z=Z.get_num(),u=goodB(A*Z.get_den()),a=goodB(u*den);V1.clear();auto&B=providers.bank;
  auto use=[&](UI q,const Big&v){if(v==0||B.first(q)!=c)return;UI k=B.tail(q);if(!k)a=goodB(a+v);else V1.push_back({k,v});};
  for(U j=0;j<n;j++)use(offer[j].recipe,goodB(u*big(offer[j].coefficient)));for(auto&x:V0)use(x.q,goodB(x.unit*z));
  std::sort(V1.begin(),V1.end(),[](auto&a,auto&b){return a.q<b.q;});U end=0;
  for(U j=0;j<V1.size();j++){auto&x=V1[j];if(end&&V1[end-1].q==x.q){V1[end-1].unit=goodB(V1[end-1].unit+x.unit);++ps.merged;}else{if(end!=j)V1[end]=std::move(x);++end;}}V1.resize(end);
  Big g=a;for(auto&x:V1)g=bgcd(g,x.unit);if(g<=0)throw std::logic_error("DPR exact gauge");a/=g;for(auto&x:V1)x.unit/=g;
  check();UI ns=next(state,c);providers.commit(state,c,ps);A=std::move(a);V0.swap(V1);state=ns;++st.bytes;ready=false;ps.peak_pending=std::max<U>(ps.peak_pending,V0.size());st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{ncl_online::Exact::reset();providers.reset();V0.clear();n=0;}
 Stats stats()override{st.pending=V0.size();st.shadow=0;return ncl_online::Base::stats();}
 ProviderStats provider_stats()override{providers.stats(ps);ps.pending=V0.size();ps.named=checked(named());return ps;}
};
extern "C" void* dpr_online_new(void*m,const Program*p,U np,U den,U memory,U bits,U seed,double seconds,U cache,int route,Stats*out,ProviderStats*ps,int*rc)noexcept{
 try{if(!m||!out||!ps||!rc||route<0||route>1)return nullptr;*rc=2;auto t=Clock::now();auto&M=*static_cast<Model*>(m);W packet=W(np)*sizeof(Program);if(packet>=memory)return nullptr;
  U cap=U(W(memory)-packet);std::unique_ptr<ncl_online::Base>x;
  if(route)x=std::make_unique<DynamicExact>(M,p,np,den,cap,bits,seed,seconds);
  else x=std::make_unique<DynamicInterval>(M,p,np,den,cap,bits,seed,seconds,cache);
  frozen_context::timecheck(t,seconds);x->memory=memory;x->st.prepare=elapsed(t);*out=x->stats();auto*q=dynamic_cast<DInterface*>(x.get());*ps=q->provider_stats();ps->prepare=elapsed(t);*rc=0;return x.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" int dpr_online_stats(void*p,ProviderStats*out)noexcept{try{auto*q=dynamic_cast<DInterface*>(static_cast<ncl_online::Base*>(p));if(!q||!out)return 2;*out=q->provider_stats();return 0;}catch(...){return 2;}}
} // namespace dpr_online

