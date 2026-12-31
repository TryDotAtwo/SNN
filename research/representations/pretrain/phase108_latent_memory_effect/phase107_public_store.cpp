// Strong matched causal control: deterministic latest completed matching
// writer proposal, not latent segmentation. Same keyed read semantics.
#include "phase105_slot_memory.cpp"
namespace public_store {
using slot_memory::Ledger;using slot_memory::Entry;using dynamic_provider::missing;using neutral_lift::divide;using dynamic_provider::maxR;
struct Commit{UI word=missing,key=missing;};
struct Event{U len=0;R expected{},compatible{};};
struct Stats{R relative,paid,expected,compatible,launches,zmax;U docs,events,commits,eligible,complete,strict,named;double seconds;};
extern "C" int public_store_run(void*model,const void*raw0,U n,const U*off,U docs,U program,U wn,U wd,U mode,U rn,U rd,I fee,U mem,double seconds,int summary,R*outlen,U D0,Stats*out)noexcept{
 try{if(!model||!out||!outlen||!off||!docs||off[0]||off[docs]!=n||!wn||!wd||!rd||mode>1)throw std::invalid_argument("public store packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("public store offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);Ledger X(m,raw,n,program,wn,wd,mem,seconds);if(D0!=m.st.maxdepth+1)throw std::invalid_argument("public store lengths");
  Stats s{};s.zmax=one();std::fill(outlen,outlen+D0,R{});R total=one();
  std::vector<Commit>commit;std::vector<Event>read;std::vector<R>g,f;W den=W(wd)*rd,wu=W(wn)*rd,ru=W(rn)*wd;
  for(U d=0;d<docs;d++){
   X.D.r.check();U a=off[d],b=off[d+1],L=b-a;X.prepare(a,b,summary,false);commit.assign(L+1,Commit{});read.assign(L,Event{});
   for(U i=0;i<L;i++){UI v=X.word_at[i];if(v==missing)continue;UI state=X.D.states[i],key=mode?m.N[state].emit:state;commit[i+X.D.ev[i].length]={v,key};++s.commits;}
   Commit slot{};for(U i=0;i<L;i++){if((i&1023)==0)X.D.r.check();if(commit[i].word!=missing)slot=commit[i];UI state=X.D.states[i],key=mode?m.N[state].emit:state;if(slot.word==missing||slot.key!=key)continue;
    auto&w=X.words[slot.word];auto&e=read[i];e.len=w.len;e.expected=X.D.probability(state,w.source,w.len);++s.eligible;U l=std::min<U>(w.len,L-i);
    if(!std::memcmp(raw+w.source,raw+a+i,l)){e.compatible=l==w.len?one():X.D.probability(X.D.states[L],w.source+l,w.len-l);if(l==w.len)++s.complete;else ++s.strict;}
   }
   if(summary){
    g.assign(L+1,R{});g[0]=one();
    for(U i=0;i<L;i++){R Z=kp(ki(wd),km(X.D.ev[i].expected,wn));s.zmax=maxR(s.zmax,divide(Z,ki(wd)));R base=divide(g[i],Z),coef=divide(km(base,wd),X.D.f[0]);
     s.launches=kp(s.launches,divide(kt(g[i],X.D.f[i]),X.D.f[0]));
     g[i+1]=kp(g[i+1],km(base,wd));auto &w=X.D.ev[i];if(w.compatible.lo.m&&i+w.length<=L)g[i+w.length]=kp(g[i+w.length],kt(base,km(w.compatible,wn)));
     auto&e=read[i];if(!e.len)continue;s.expected=kp(s.expected,kt(kt(coef,X.D.f[i]),e.expected));
     if(e.compatible.lo.m){U l=std::min<U>(e.len,L-i);R c=kt(coef,kt(e.compatible,i+e.len<=L?X.D.f[i+e.len]:one()));s.compatible=kp(s.compatible,c);outlen[l]=kp(outlen[l],c);}
    }
   }else{
    f.assign(L+1,R{});f[L]=one();
    for(U i=L;i;){--i;if((i&4095)==0)X.D.r.check();auto&w=X.D.ev[i];auto&r=read[i];R Z=kp(kp(ki(den),km(w.expected,wu)),km(r.expected,ru)),z=km(f[i+1],den);
     if(w.compatible.lo.m){R q=km(w.compatible,wu);if(i+w.length<=L)q=kt(q,f[i+w.length]);z=kp(z,q);}
     if(r.compatible.lo.m){R q=km(r.compatible,ru);if(i+r.len<=L)q=kt(q,f[i+r.len]);z=kp(z,q);}f[i]=divide(z,Z);
    }total=kt(total,f[0]);
   }
   W named=W(X.st.named)+W(commit.capacity())*sizeof(Commit)+W(read.capacity())*sizeof(Event)+W(g.capacity()+f.capacity())*sizeof(R);
   if(named>mem)throw std::length_error("public store payload");s.named=std::max(s.named,U(named));++s.docs;s.events+=L;
  }
  s.relative=s.paid=total;for(auto*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("public fee");p->e=I(e);}
  s.seconds=elapsed(X.D.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"public store: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
