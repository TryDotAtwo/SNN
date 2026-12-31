// Exact directed uniform APR1 posterior sufficient statistics.
// Strict censor range credits stored as positive endpoint additions,
// recovered via directed subtraction in arbitrary-precision Python.
#include "phase118_prefix_provider.cpp"
namespace hazard_posterior {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using neutral_lift::divide;using prefix_provider::mul;using prefix_provider::add_count;
struct Stats{R relative;U docs,events,span_events,named,strict_ranges;double seconds;};
extern "C" int prefix_posterior_run(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,U pn,U pd,U K,R*J,R*M,R*S,R*E,U mem,double seconds,Stats*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!wd||!dd||!wn||!pd||!pn||!K||!J||!M||!S||!E)throw std::invalid_argument("hazard posterior packet");
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n||off[d+1]-off[d]+1>=K)throw std::invalid_argument("hazard posterior offsets");
 auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
 W ext=W(K)*4*sizeof(R);if(ext>=mem)throw std::length_error("posterior histogram payload");
 Dynamic X(m,raw,n,std::array<Program,1>{Program{prog,wn}}.data(),1,wd,mem-U(ext),seconds);
 std::fill(J,J+K,R{});std::fill(M,M+K,R{});std::fill(S,S+K,R{});std::fill(E,E+K,R{});
 W den=mul(mul(wd,dd),pd),wr=mul(mul(wn,dd),pd),dr=mul(mul(dn,wd),pd),ar=mul(mul(wd,dd),pn);
 Stats s{};R total=one();std::vector<UI> donor;std::vector<R> f,g,normal;
 for(U d=0;d<docs;d++){X.r.check();U a=off[d],b=off[d+1],L=b-a;X.build(a,b);
  W need=ext+X.stats.named+W(std::max<U>(donor.capacity(),L))*sizeof(UI)+W(std::max<U>(f.capacity(),L+1)+std::max<U>(g.capacity(),L+1)+std::max<U>(normal.capacity(),L))*sizeof(R);if(need>mem)throw std::length_error("posterior projected payload");
  donor.resize(L);std::fill(X.lastnode.begin(),X.lastnode.end(),dynamic_provider::missing);std::fill(X.lastrow.begin(),X.lastrow.end(),dynamic_provider::missing);
  for(U i=0;i<L;i++){UI st=X.states[i],row=X.r.m.N[st].emit;donor[i]=prog==0?X.lastnode[st]:X.lastrow[row];X.lastnode[st]=UI(i);X.lastrow[row]=UI(i);}
  f.assign(L+1,R{});f[L]=one();normal.resize(L);
  for(U i=L;i;){--i;if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(den),km(e.expected,wr)),z=km(f[i+1],den);
   if(e.length){Z=kp(Z,ki(dr));if(e.compatible.lo.m){R q=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));if(i+e.length<=L)q=kt(q,f[i+e.length]);z=kp(z,q);}}
   UI j=donor[i];if(j!=dynamic_provider::missing){U len=i-j,lim=std::min<U>(len,L-i);Z=kp(Z,ki(ar));R prob=one(),sum{};U k=0;
    for(;k<lim&&raw[a+j+k]==raw[a+i+k];k++){prob=kt(prob,X.r.prob(X.states[i+k],raw[a+i+k]));sum=kp(sum,divide(f[i+k+1],prob));}
    if(k==lim&&lim==L-i&&len>lim)sum=kp(sum,km(divide(one(),prob),len-lim));
    z=kp(z,divide(km(sum,ar),ki(len)));
   }
   normal[i]=Z;f[i]=divide(z,Z);
  }
  g.assign(L+1,R{});g[0]=one();
  for(U i=0;i<L;i++){if((i&4095)==0)X.r.check();auto&e=X.ev[i];R coeff=divide(g[i],normal[i]);g[i+1]=kp(g[i+1],km(coeff,den));
   if(e.length&&e.compatible.lo.m&&i+e.length<=L){R q=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));g[i+e.length]=kp(g[i+e.length],kt(coeff,q));}
   UI j=donor[i];if(j==dynamic_provider::missing)continue;add_count(s.span_events,1);U len=i-j,lim=std::min<U>(len,L-i);R unit=divide(km(coeff,ar),ki(len)),prob=one();U k=0;
   for(;k<lim&&raw[a+j+k]==raw[a+i+k];k++){
    prob=kt(prob,X.r.prob(X.states[i+k],raw[a+i+k]));R q=divide(unit,prob);g[i+k+1]=kp(g[i+k+1],q);
    R post=divide(kt(q,f[i+k+1]),f[0]);J[k+1]=kp(J[k+1],post);M[len]=kp(M[len],post);
   }
   if(k==lim&&lim==L-i&&len>lim){R post=divide(divide(unit,prob),f[0]);S[lim+1]=kp(S[lim+1],post);E[len+1]=kp(E[len+1],post);M[len]=kp(M[len],km(post,len-lim));add_count(s.strict_ranges,1);}
  }
  total=kt(total,f[0]);W actual=ext+X.stats.named+W(donor.capacity())*sizeof(UI)+W(f.capacity()+g.capacity()+normal.capacity())*sizeof(R);if(actual>mem)throw std::length_error("posterior actual payload");
  s.named=std::max(s.named,U(actual));add_count(s.docs,1);add_count(s.events,L);
 }
 s.relative=total;s.seconds=elapsed(X.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"hazard posterior: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
