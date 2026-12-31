#include "phase109_direct_provider.cpp"
namespace direct_provider {
struct Bin{R J,JP,M,E;};
struct BinStats{U docs,events,available,used,named;double seconds;};
extern "C" int direct_provider_bins(void*model,const void*raw0,U n,const U*off,U docs,U program,U wn,U wd,U mem,double seconds,Bin*bins,U nb,BinStats*out)noexcept{
 try{if(!model||!out||!bins||!nb||!off||!docs||off[0]||off[docs]!=n||!wd||!wn)throw std::invalid_argument("direct bin packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("direct bin offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
  W external=W(nb)*sizeof(Bin);if(external>=mem)throw std::length_error("direct bin cap");
  Dynamic X(m,raw,n,std::array<Program,1>{Program{program,wn}}.data(),1,wd,mem-U(external),seconds);BinStats s{};std::vector<R>g;
  std::fill(bins,bins+nb,Bin{});
  for(U d=0;d<docs;d++){X.r.check();U a=off[d],b=off[d+1],L=b-a;X.build(a,b);X.score(L);g.assign(L+1,R{});g[0]=one();
   for(U i=0;i<L;i++){if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(wd),km(e.expected,wn)),base=divide(g[i],Z),coef=divide(base,X.f[0]);
    R launch=divide(kt(g[i],X.f[i]),X.f[0]);g[i+1]=kp(g[i+1],km(base,wd));
    if(!e.length)continue;++s.available;I k=-(e.expected.hi.e+63);if(k<0)k=0;if(U(k)>=nb)throw std::length_error("direct bin exponent bound");auto&q=bins[k];
    q.M=kp(q.M,launch);q.E=kp(q.E,divide(km(launch,wd),Z));
    if(e.compatible.lo.m){R v=km(e.compatible,wn),J=kt(coef,v);bool complete=i+e.length<=L;
     if(complete){g[i+e.length]=kp(g[i+e.length],kt(base,v));J=kt(J,X.f[i+e.length]);}
     q.J=kp(q.J,J);q.JP=kp(q.JP,kt(J,e.expected));
    }
   }
   W named=external+W(X.stats.named)+W(X.f.capacity()+g.capacity())*sizeof(R);if(named>mem)throw std::length_error("direct bin named cap");s.named=std::max(s.named,U(named));++s.docs;s.events+=L;
  }
  for(U i=0;i<nb;i++)s.used+=bins[i].M.lo.m!=0;s.seconds=elapsed(X.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"direct bins: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
