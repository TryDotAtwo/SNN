// Law-neutral latent store effect: the accepted causal provider writes its
// chosen word on completion. At reader rate zero, marginal raw law is exactly
// DPR1. All-use first derivative for a read retaining the slot.
#include "phase102_causal_provider.cpp"
namespace slot_memory {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using dynamic_provider::missing;
using neutral_lift::divide;using dynamic_provider::maxR;
struct Entry{U source,len;UI terminal;};
struct Delivery{UI word;R mass;UI next;};
struct Stats{R expected,compatible,launches,zmax;U docs,events,stores,unique_words,max_words,max_active,active_queries,cache_hits,cache_misses,direct_queries,named;double seconds;};
class Ledger{
 public:
 Dynamic D;const uint8_t*raw;U n,den,u;U key;
 std::vector<Entry>words;std::vector<UI>word_at,id,latest,si;std::vector<UI>states_unique;
 std::vector<R>gauge,weight,cache;std::vector<UI>active,head;std::vector<Delivery>delivery;
 std::vector<R>Dl;Stats st{};
 Ledger(frozen_context::Model&m,const uint8_t*x,U N,U program,U numerator,U denominator,U mem,double sec):
 D(m,x,N,std::array<Program,1>{Program{program,numerator}}.data(),1,denominator,mem,sec),raw(x),n(N),den(denominator),u(numerator),key(program){
  if(!u||!den)throw std::invalid_argument("slot writer");
  id.resize(m.N.size());latest.resize(key==0?m.N.size():m.F.size());si.resize(m.N.size());
  Dl.resize(m.st.maxdepth+1);st.zmax=one();
 }
 void prepare(U a,U b,bool exposure=true,bool use_cache=true){
  U L=b-a;D.build(a,b);if(exposure)D.score(L);word_at.assign(L,missing);words.clear();words.push_back({0,0,0});std::fill(id.begin(),id.end(),missing);std::fill(latest.begin(),latest.end(),missing);
  for(U i=0;i<L;i++){
   UI s=D.states[i],k=key==0?s:D.r.m.N[s].emit,j=latest[k];latest[k]=UI(i);
   auto &e=D.ev[i];if(j==missing||!e.length||!e.compatible.lo.m||i+e.length>L)continue;
   UI q=0;for(U z=0;z<e.length;z++){q=D.r.m.child(q,raw[a+j+z]);if(!q)throw std::logic_error("slot selected word");}
   if(!D.r.m.N[q].direct)throw std::logic_error("slot dictionary terminal");
   if(id[q]==missing){id[q]=words.size();words.push_back({a+j,e.length,q});}
   word_at[i]=id[q];++st.stores;
  }
  st.unique_words+=words.size()-1;st.max_words=std::max<U>(st.max_words,words.size()-1);
  std::fill(si.begin(),si.end(),missing);states_unique.clear();for(U i=0;i<L;i++){UI q=D.states[i];if(si[q]==missing){si[q]=states_unique.size();states_unique.push_back(q);}}
  if(exposure){gauge.assign(L+1,R{});gauge[0]=one();for(U i=0;i<L;i++){
   R Z=kp(ki(den),km(D.ev[i].expected,u));gauge[i+1]=kt(gauge[i],divide(ki(den),Z));st.zmax=maxR(st.zmax,divide(Z,ki(den)));
  }
  weight.assign(words.size(),R{});weight[0]=one();active.clear();active.reserve(words.size()-1);head.assign(L+1,missing);delivery.clear();delivery.reserve(L);}
  W named=W(D.stats.named)+W(D.f.capacity())*sizeof(R)+W(words.capacity())*sizeof(Entry)+W(word_at.capacity()+id.capacity()+latest.capacity()+si.capacity()+states_unique.capacity()+active.capacity()+head.capacity())*sizeof(UI)+W(gauge.capacity()+weight.capacity()+Dl.capacity())*sizeof(R)+W(delivery.capacity())*sizeof(Delivery);
  if(named>D.r.mem)throw std::length_error("slot source payload");
  W cells=W(states_unique.size())*words.size();
  // Reuse only if full actual state/word table fits, and potential repeated
  // query work exceeds table cell count. Otherwise exact streaming fallback.
  if(use_cache&&cells<=W(L)*words.size()&&cells*sizeof(R)<=D.r.mem-named&&cells<=SIZE_MAX/sizeof(R))cache.assign(size_t(cells),R{});else {std::vector<R>empty;cache.swap(empty);}
  named+=W(cache.capacity())*sizeof(R);if(named>D.r.mem)throw std::length_error("slot cache payload");st.named=std::max(st.named,U(named));
 }
 R hypothetical(UI s,UI v){
  auto&w=words[v];if(cache.empty()){++st.direct_queries;return D.probability(s,w.source,w.len);}
  R&z=cache[U(si[s])*words.size()+v];if(z.lo.m){++st.cache_hits;return z;}++st.cache_misses;z=D.probability(s,w.source,w.len);return z;
 }
 void doc(U a,U b){
  U L=b-a;prepare(a,b);R total=one(); // cumulative latest-write gauge sum
  for(U i=0;i<L;i++){
   if((i&1023)==0)D.r.check();
   for(UI h=head[i];h!=missing;h=delivery[h].next){auto &v=delivery[h];if(!weight[v.word].lo.m)active.push_back(v.word);weight[v.word]=kp(weight[v.word],v.mass);total=kp(total,v.mass);}
   st.max_active=std::max<U>(st.max_active,active.size());R alpha=kt(gauge[i],total);R f0=D.f[0],Z=kp(ki(den),km(D.ev[i].expected,u));
   R coeff=divide(km(gauge[i],den),kt(Z,f0));R M=divide(kt(alpha,D.f[i]),f0);st.launches=kp(st.launches,M);
   R ev{};UI s=D.states[i];
   for(UI v:active){
    ++st.active_queries;auto &w=words[v];R q=hypothetical(s,v);ev=kp(ev,kt(weight[v],q));U l=std::min<U>(w.len,L-i);
    if(std::memcmp(raw+w.source,raw+a+i,l)!=0)continue;
    R c=l==w.len?one():D.probability(D.states[L],w.source+l,w.len-l);
    R future=l==w.len?D.f[i+l]:one();
    R z=kt(coeff,kt(weight[v],kt(c,future)));Dl[l]=kp(Dl[l],z);st.compatible=kp(st.compatible,z);
   }
   st.expected=kp(st.expected,kt(kt(coeff,D.f[i]),ev));
   UI v=word_at[i];if(v!=missing){U end=i+D.ev[i].length;R x=divide(kt(alpha,km(D.ev[i].compatible,u)),Z);R inc=divide(x,gauge[end]);UI k=delivery.size();delivery.push_back({v,inc,head[end]});head[end]=k;}
  }
  ++st.docs;st.events+=L;
 }
};
extern "C" int slot_read_exposure(void*model,const void*raw0,U n,const U*off,U docs,U program,U numerator,U denominator,U mem,double seconds,R*out_bylen,U len,Stats*out)noexcept{
 try{if(!model||!out||!out_bylen||!off||!docs||off[0]||off[docs]!=n)throw std::invalid_argument("slot packet");
  for(U j=0;j<docs;j++)if(off[j]>off[j+1]||off[j+1]>n)throw std::invalid_argument("slot offsets");
  Ledger X(*static_cast<frozen_context::Model*>(model),static_cast<const uint8_t*>(raw0),n,program,numerator,denominator,mem,seconds);
  if(len!=X.Dl.size())throw std::invalid_argument("slot length output");
  for(U j=0;j<docs;j++){X.D.r.check();X.doc(off[j],off[j+1]);}
  std::copy(X.Dl.begin(),X.Dl.end(),out_bylen);X.st.seconds=elapsed(X.D.r.start);*out=X.st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"slot exposure: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
