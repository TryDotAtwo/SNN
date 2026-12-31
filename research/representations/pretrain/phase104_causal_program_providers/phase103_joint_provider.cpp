// Joint proper shadow duration, static effective operations, and causal
// dynamic provider program output; one positive raw marginal chart.
#include "phase102_causal_provider.cpp"
namespace joint_provider {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using dynamic_provider::missing;
using neutral_lift::Runner;using neutral_lift::Word;using neutral_lift::divide;
struct Stats{R relative,paid;U docs,events,static_words,dynamic_programs,static_terms,dynamic_terms,strict_terms,named;double seconds;};
extern "C" int joint_provider_score(void*model,const void*raw0,U n,const U*off,U docs,const U*len,U depth,U den,const uint8_t*bank,U nb,const Word*words,U nw,const Program*providers,U np,I fee,U mem,double seconds,Stats*out)noexcept{
 try{
  auto start=Clock::now();if(!model||!out||!off||!docs||off[0]||off[docs]!=n)throw std::invalid_argument("joint provider packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("joint offsets");
  auto& m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
  Runner S(m,raw,n,len,depth,den,bank,nb,words,nw,mem,seconds,true);
  if(S.s.named>=mem)throw std::length_error("joint static cap");
  Dynamic P(m,raw,n,providers,np,den,mem-S.s.named,seconds-elapsed(start));
  std::vector<U>lens;for(U l=1;l<=depth;l++)if(S.tickets[l])lens.push_back(l);
  std::vector<R>f;R total=one();Stats st{};st.static_words=nw;st.dynamic_programs=np;
  for(U d=0;d<docs;d++){
   S.check();U a=off[d],b=off[d+1],L=b-a;P.build(a,b);
   if(W(P.stats.named)+S.s.named+W(L+1)*sizeof(R)>mem)throw std::length_error("joint per-doc cap");
   f.assign(L+1,R{});f[L]=one();W named=W(P.stats.named)+S.s.named+W(f.capacity())*sizeof(R)+W(lens.capacity())*sizeof(U);
   if(named>mem)throw std::length_error("joint actual payload");st.named=std::max(st.named,U(named));
   for(U i=L;i;){--i;if((i&1023)==0)S.check();U remain=L-i;R z=ki(S.tail[std::min(remain,depth)]*den),Z=S.norm(P.states[i]);
    for(U l:lens){if(l>remain)break;z=kp(z,km(f[i+l],W(S.tickets[l])*den));}
    UI q=0;
    for(U j=0;j<std::min(depth,remain);j++){
     unsigned c=raw[a+i+j];auto it=std::lower_bound(S.T[q].child.begin(),S.T[q].child.end(),std::pair<unsigned,UI>{c,0});if(it==S.T[q].child.end()||it->first!=c){q=missing;break;}
     q=it->second;auto &node=S.T[q];if(node.odds){z=kp(z,km(f[i+j+1],S.coeff(j+1,node.odds)));++st.static_terms;}
    }
    if(q!=missing&&remain<depth&&!S.T[q].child.empty()){z=kp(z,S.hypothetical(q,P.states[L],one(),false));++st.strict_terms;}
    for(U k=0;k<np;k++){
     auto &e=P.ev[i*np+k];U u=P.pr[k].odds;if(!u||!e.length)continue;
     W coeff=S.total*u;Z=kp(Z,km(e.expected,coeff));
     if(e.compatible.lo.m){R w=km(e.compatible,coeff);if(e.length<=remain)w=kt(w,f[i+e.length]);else ++st.strict_terms;z=kp(z,w);++st.dynamic_terms;}
    }
    f[i]=divide(z,Z);
   }
   total=kt(total,f[0]);st.docs++;st.events+=L;
  }
  st.relative=st.paid=total;for(auto*p:{&st.paid.lo,&st.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("joint provider fee");p->e=I(e);}
  st.seconds=elapsed(start);*out=st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"joint provider: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
