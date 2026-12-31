// Proper singleton-shadow dynamic continuation providers; all words derived
// solely from previously observed complete context-dictionary prefixes.
// Source scorer shares the immutable FNG state/probability engine.
#include <set>
#include "phase100_neutral_lift_native.cpp"
namespace dynamic_provider {
using neutral_lift::Runner;using frozen_context::Model;using neutral_lift::divide;
static constexpr UI missing=UINT32_MAX;
struct Program{U id,odds;};
struct Event{UI length=0;R expected{},compatible{};};
struct Summary{R expected{},compatible{},nonoverlap{};U available=0,complete=0,strict=0,bytes=0;};
struct Stats{R relative,paid;U docs,events,programs,available,complete,strict,named,lookups;double seconds;};
static R maxR(R a,R b){return {cmpS(a.lo,b.lo)<0?b.lo:a.lo,cmpS(a.hi,b.hi)<0?b.hi:a.hi};}
class Dynamic{
 public:
 Runner r;const uint8_t*raw;U n;std::vector<Program>pr;U den;std::vector<UI>states,lastnode,lastrow;
 std::vector<Event>ev;std::vector<R>f;std::vector<R>best;std::vector<Summary>summ;
 Stats stats{};
 Dynamic(Model&m,const uint8_t*x,U N,const Program*p,U np,U v,U memory,double sec):
  r(m,x,N,std::array<U,2>{0,1}.data(),1,1,nullptr,0,nullptr,0,memory,sec),raw(x),n(N),den(v){
  if(!np||!p||!v)throw std::invalid_argument("provider packet");
  std::set<U>ids;for(U j=0;j<np;j++){if(p[j].id>1||!ids.insert(p[j].id).second)throw std::invalid_argument("provider ID");pr.push_back(p[j]);}
  W b=W(r.s.named)+W(m.N.size()+m.F.size())*sizeof(UI)+W(np)*sizeof(Summary);
  if(b>memory)throw std::length_error("provider fixed payload");
  lastnode.resize(m.N.size());lastrow.resize(m.F.size());summ.resize(np);stats.programs=np;
 }
 UI best_word_len(U j,U i){
  // Caller j<i; reading ends before i, no future. Direct terminal only,
  // not fallback emit, because word spelling must be an actual dictionary row.
  UI q=0,ret=0;for(U k=j;k<i;k++){q=r.m.child(q,raw[k]);if(!q)break;if(r.m.N[q].direct)ret=UI(k-j+1);}return ret;
 }
 R probability(UI state,U source,U len){
  R z=one();for(U j=0;j<len;j++){unsigned c=raw[source+j];z=kt(z,r.prob(state,c));state=r.next(state,c);}return z;
 }
 void build(U a,U b){
  U L=b-a,K=pr.size();if(L>=missing)throw std::length_error("provider document");
  W capacity=W(r.s.named)+W(lastnode.capacity()+lastrow.capacity())*sizeof(UI)+W(L+1)*(sizeof(UI)+2*sizeof(R))+W(L)*K*sizeof(Event)+W(K)*sizeof(Summary);
  if(capacity>r.mem||W(L)*K>SIZE_MAX/sizeof(Event))throw std::length_error("provider document payload");
  states.resize(L+1);states[0]=0;for(U i=0;i<L;i++)states[i+1]=r.next(states[i],raw[a+i]);
  std::fill(lastnode.begin(),lastnode.end(),missing);std::fill(lastrow.begin(),lastrow.end(),missing);
  ev.assign(L*K,Event{});
  for(U i=0;i<L;i++){
   if((i&4095)==0)r.check();UI state=states[i],row=r.m.N[state].emit;
   for(U k=0;k<K;k++){
    UI j=(pr[k].id==0?lastnode[state]:lastrow[row]);if(j==missing)continue;
    U len=best_word_len(a+j,a+i);if(!len)continue;
    auto &e=ev[i*K+k];e.length=len;e.expected=probability(state,a+j,len);
    U z=std::min<U>(len,L-i);
    if(std::memcmp(raw+a+j,raw+a+i,z)==0)e.compatible=(z==len?one():probability(states[L],a+j+z,len-z));
   }
   lastnode[state]=UI(i);lastrow[row]=UI(i);
  }
  W actual=W(r.s.named)+W(lastnode.capacity()+lastrow.capacity()+states.capacity())*sizeof(UI)+W(ev.capacity())*sizeof(Event)+W(f.capacity()+best.capacity())*sizeof(R)+W(summ.capacity())*sizeof(Summary);
  if(actual>r.mem)throw std::length_error("provider actual payload");
  stats.named=std::max(stats.named,U(actual));
 }
 void summarize(U L){
  U K=pr.size();for(U k=0;k<K;k++){
   auto &s=summ[k];best.assign(L+1,R{});
   for(U i=0;i<L;i++){
    if(i)best[i]=maxR(best[i],best[i-1]);auto &e=ev[i*K+k];if(!e.length)continue;
    s.expected=kp(s.expected,e.expected);++s.available;s.bytes+=e.length;
    if(e.compatible.lo.m){s.compatible=kp(s.compatible,e.compatible);U end=std::min<U>(L,i+e.length);best[end]=maxR(best[end],kp(best[i],e.compatible));if(i+e.length<=L)++s.complete;else ++s.strict;}
   }
   if(L)best[L]=maxR(best[L],best[L-1]);s.nonoverlap=kp(s.nonoverlap,best[L]);
  }
 }
 R score(U L){
  U K=pr.size();f.assign(L+1,R{});f[L]=one();
  for(U i=L;i;){--i;if((i&4095)==0)r.check();R numerator=km(f[i+1],den),normalizer=ki(den);
   for(U k=0;k<K;k++){auto &e=ev[i*K+k];U u=pr[k].odds;if(!u||!e.length)continue;
    normalizer=kp(normalizer,km(e.expected,u));
    if(e.compatible.lo.m){R t=km(e.compatible,u);if(i+e.length<=L)t=kt(t,f[i+e.length]);numerator=kp(numerator,t);}
   }f[i]=divide(numerator,normalizer);
  }
  return f[0];
 }
 Stats run(const U*off,U docs,I fee,bool summary,Summary*out){
  if(!off||!docs||off[0]||off[docs]!=n)throw std::invalid_argument("provider offsets");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("provider offsets");
  R total=one();
  for(U d=0;d<docs;d++){r.check();U L=off[d+1]-off[d];build(off[d],off[d+1]);summarize(L);if(!summary)total=kt(total,score(L));stats.docs++;stats.events+=L;}
  for(U k=0;k<pr.size();k++){stats.available+=summ[k].available;stats.complete+=summ[k].complete;stats.strict+=summ[k].strict;out[k]=summ[k];}
  stats.lookups=r.ss.lookups;stats.relative=total;stats.paid=total;
  for(S*p:{&stats.paid.lo,&stats.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("provider fee");p->e=I(e);}
  stats.seconds=elapsed(r.start);return stats;
 }
};
extern "C" int dynamic_provider_run(void*model,const uint8_t*raw,U n,const U*off,U docs,const Program*p,U np,U den,I fee,U memory,double seconds,int summary,Summary*results,Stats*out)noexcept{
 try{if(!model||!results||!out)throw std::invalid_argument("provider ABI");Dynamic D(*static_cast<Model*>(model),raw,n,p,np,den,memory,seconds);*out=D.run(off,docs,fee,summary!=0,results);return 0;}catch(const std::exception&e){fprintf(stderr,"dynamic provider: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
