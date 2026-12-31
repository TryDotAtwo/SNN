// True all-use latent launch posterior for arbitrary causal provider outputs.
#include "phase102_causal_provider.cpp"
namespace dynamic_provider {
struct Credit{R boosts{},exposure{};};
struct PostStat{R launches{},shadow{};U docs,events,programs,named;double seconds;};
static PostStat post(Dynamic&D,const U*off,U docs,Credit*out){
 if(!off||!docs||off[0]||off[docs]!=D.n||!out)throw std::invalid_argument("provider post packet");
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>D.n)throw std::invalid_argument("provider post offsets");
 U K=D.pr.size();for(U j=0;j<K;j++)out[j]={};
 PostStat s{};s.programs=K;
 std::vector<R>g;
 for(U d=0;d<docs;d++){
  D.r.check();U L=off[d+1]-off[d];D.build(off[d],off[d+1]);D.score(L);W live=W(D.r.s.named)+W(D.lastnode.capacity()+D.lastrow.capacity()+D.states.capacity())*sizeof(UI)+W(D.ev.capacity())*sizeof(Event)+W(D.f.capacity()+D.best.capacity())*sizeof(R)+W(D.summ.capacity())*sizeof(Summary);if(live>D.r.mem)throw std::length_error("provider posterior scored cap");D.stats.named=std::max(D.stats.named,U(live));
  if(W(D.stats.named)+W(L+1)*sizeof(R)>D.r.mem)throw std::length_error("provider posterior capacity");
  g.assign(L+1,R{});g[0]=one();
  if(W(D.stats.named)+W(g.capacity())*sizeof(R)>D.r.mem)throw std::length_error("provider posterior actual cap");
  s.named=std::max(s.named,D.stats.named+g.capacity()*sizeof(R));
  for(U i=0;i<L;i++){
   if((i&4095)==0)D.r.check();R Z=ki(D.den);for(U k=0;k<K;k++){auto &e=D.ev[i*K+k];if(e.length)Z=kp(Z,km(e.expected,D.pr[k].odds));}
   R base=divide(g[i],Z),coef=divide(base,D.f[0]),launch=divide(kt(g[i],D.f[i]),D.f[0]);s.launches=kp(s.launches,launch);
   R sh=km(base,D.den);g[i+1]=kp(g[i+1],sh);s.shadow=kp(s.shadow,kt(km(coef,D.den),D.f[i+1]));
   for(U k=0;k<K;k++){
    auto &e=D.ev[i*K+k];if(!e.length)continue;
    out[k].exposure=kp(out[k].exposure,divide(km(kt(launch,e.expected),D.den),Z));
    if(!e.compatible.lo.m)continue;
    R w=km(e.compatible,D.pr[k].odds),p=kt(coef,w);
    if(i+e.length<=L){g[i+e.length]=kp(g[i+e.length],kt(base,w));p=kt(p,D.f[i+e.length]);}
    out[k].boosts=kp(out[k].boosts,p);
   }
  }
  ++s.docs;s.events+=L;
 }
 s.seconds=elapsed(D.r.start);return s;
}
extern "C" int dynamic_provider_posterior(void*model,const uint8_t*raw,U n,const U*off,U docs,const Program*p,U np,U den,U memory,double seconds,Credit*results,PostStat*out)noexcept{
 try{if(!model||!results||!out)throw std::invalid_argument("provider posterior ABI");Dynamic D(*static_cast<Model*>(model),raw,n,p,np,den,memory,seconds);*out=post(D,off,docs,results);return 0;}catch(const std::exception&e){fprintf(stderr,"dynamic provider posterior: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
