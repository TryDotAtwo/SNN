// Proper direct+relative causal program gate on the same immutable
// provider output. Direct arm mass independent of base word probability.
#include "phase102_causal_provider.cpp"
namespace direct_provider {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using neutral_lift::divide;
struct Stats{R relative,paid,J,JP,M,E,D,max_inverse;U docs,events,available,complete,strict,named;double seconds;};
extern "C" int direct_provider_run(void*model,const void*raw0,U n,const U*off,U docs,U program,U wn,U wd,U dn,U dd,I fee,U mem,double seconds,int summary,Stats*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!wd||!dd||!wn)throw std::invalid_argument("direct gate packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("direct offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);Dynamic X(m,raw,n,std::array<Program,1>{Program{program,wn}}.data(),1,wd,mem,seconds);Stats s{};R total=one();
  W den=W(wd)*dd,wr=W(wn)*dd,dr=W(dn)*wd;std::vector<R>g,f;
  for(U d=0;d<docs;d++){X.r.check();U a=off[d],b=off[d+1],L=b-a;X.build(a,b);
   if(summary){X.score(L);g.assign(L+1,R{});g[0]=one();
    for(U i=0;i<L;i++){if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(wd),km(e.expected,wn)),base=divide(g[i],Z),coef=divide(base,X.f[0]);
     R launch=divide(kt(g[i],X.f[i]),X.f[0]);g[i+1]=kp(g[i+1],km(base,wd));
     if(!e.length)continue;++s.available;s.M=kp(s.M,launch);s.E=kp(s.E,divide(km(launch,wd),Z));
     if(e.compatible.lo.m){R v=km(e.compatible,wn),J=kt(coef,v);bool complete=i+e.length<=L;
      if(complete){g[i+e.length]=kp(g[i+e.length],kt(base,v));J=kt(J,X.f[i+e.length]);++s.complete;}else ++s.strict;
      s.J=kp(s.J,J);s.JP=kp(s.JP,kt(J,e.expected));R inverse=divide(e.compatible,e.expected);s.D=kp(s.D,kt(km(coef,wd),kt(inverse,complete?X.f[i+e.length]:one())));
      s.max_inverse=dynamic_provider::maxR(s.max_inverse,inverse);
     }
    }
   }else{
    f.assign(L+1,R{});f[L]=one();
    for(U i=L;i;){--i;if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(den),km(e.expected,wr)),z=km(f[i+1],den);
     if(e.length){++s.available;Z=kp(Z,ki(dr));
      if(e.compatible.lo.m){R q=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));
       if(i+e.length<=L){q=kt(q,f[i+e.length]);++s.complete;}else ++s.strict;z=kp(z,q);}
     }f[i]=divide(z,Z);
    }
    total=kt(total,f[0]);
   }
   W actual=W(X.stats.named)+W(X.f.capacity()+g.capacity()+f.capacity())*sizeof(R);
   if(actual>mem)throw std::length_error("direct gate payload");s.named=std::max(s.named,U(actual));++s.docs;s.events+=L;
  }
  s.relative=s.paid=total;for(auto*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("direct fee");p->e=I(e);}
  s.seconds=elapsed(X.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"direct gate: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
