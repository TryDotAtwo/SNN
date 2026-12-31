// Shared reverse-hazard length law on nested arbitrary donor prefix support.
// Exact nonnegative run form; never enumerates unmatched offered lengths.
#include "phase118_prefix_provider.cpp"
namespace hazard_provider {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using neutral_lift::divide;using prefix_provider::mul;using prefix_provider::add_count;
struct Hazard{U d,num,den;};
struct Run{U lo,hi;R unit;};
struct Stats{R relative,paid;U docs,events,span_events,offered_lengths,matched_lengths,strict_lengths,run_builds,run_terms,named;double seconds;};
static void runs(U L,const Hazard*H,U K,std::vector<Run>&V){
 V.clear();R survive=one();U b=L;
 const Hazard*end=std::upper_bound(H,H+K,L,[](U n,const Hazard&r){return n<r.d;});
 for(const Hazard*p=end;p!=H;){--p;U d=p->d;
  if(b>d){R u=divide(survive,ki(b));V.push_back({d+1,b,u});survive=km(u,d);}
  R stop=divide(km(survive,p->num),ki(p->den));V.push_back({d,d,stop});survive=divide(km(survive,p->den-p->num),ki(p->den));b=d-1;
 }
 if(b)V.push_back({1,b,divide(survive,ki(b))});
 std::reverse(V.begin(),V.end());
}
extern "C" int hazard_provider_run(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,U pn,U pd,const Hazard*H,U K,I fee,U mem,double seconds,Stats*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!wd||!dd||!wn||!pd||!pn||!H||!K)throw std::invalid_argument("hazard packet");
 for(U k=0;k<K;k++)if(H[k].d<2||!H[k].den||H[k].num>H[k].den||(k&&H[k-1].d>=H[k].d))throw std::invalid_argument("hazard law");
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("hazard offsets");
 auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
 W extra=W(K)*sizeof(Hazard)+(W(2)*K+1)*sizeof(Run);if(extra>=mem)throw std::length_error("hazard run payload");
 Dynamic X(m,raw,n,std::array<Program,1>{Program{prog,wn}}.data(),1,wd,mem-U(extra),seconds);
 W den=mul(mul(wd,dd),pd),wr=mul(mul(wn,dd),pd),dr=mul(mul(dn,wd),pd),ar=mul(mul(wd,dd),pn);
 Stats s{};R total=one();std::vector<UI> donor;std::vector<R> f;std::vector<Run> V;V.reserve(2*K+1);
 for(U d=0;d<docs;d++){X.r.check();U a=off[d],b=off[d+1],L=b-a;X.build(a,b);
  W need=W(K)*sizeof(Hazard)+W(V.capacity())*sizeof(Run)+X.stats.named+W(std::max<U>(donor.capacity(),L))*sizeof(UI)+W(std::max<U>(f.capacity(),L+1))*sizeof(R);if(need>mem)throw std::length_error("hazard projected payload");
  donor.resize(L);std::fill(X.lastnode.begin(),X.lastnode.end(),dynamic_provider::missing);std::fill(X.lastrow.begin(),X.lastrow.end(),dynamic_provider::missing);
  for(U i=0;i<L;i++){UI st=X.states[i],row=X.r.m.N[st].emit;donor[i]=prog==0?X.lastnode[st]:X.lastrow[row];X.lastnode[st]=UI(i);X.lastrow[row]=UI(i);}
  f.assign(L+1,R{});f[L]=one();
  for(U i=L;i;){--i;if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(den),km(e.expected,wr)),z=km(f[i+1],den);
   if(e.length){Z=kp(Z,ki(dr));if(e.compatible.lo.m){R q=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));if(i+e.length<=L)q=kt(q,f[i+e.length]);z=kp(z,q);}}
   UI j=donor[i];if(j!=dynamic_provider::missing){U len=i-j,lim=std::min<U>(len,L-i);Z=kp(Z,ki(ar));add_count(s.span_events,1);add_count(s.offered_lengths,len);
    if(lim&&raw[a+j]==raw[a+i]){
     runs(len,H,K,V);add_count(s.run_builds,1);add_count(s.run_terms,V.size());U v=0,k=0;R prob=one(),sum{};
     for(;k<lim&&raw[a+j+k]==raw[a+i+k];k++){
      while(V[v].hi<k+1)++v;prob=kt(prob,X.r.prob(X.states[i+k],raw[a+i+k]));R p=V[v].unit;
      if(p.hi.m)sum=kp(sum,kt(p,divide(f[i+k+1],prob)));add_count(s.matched_lengths,1);
     }
     if(k==lim&&lim==L-i&&len>lim){R tail{};for(auto&r:V)if(r.hi>lim)tail=kp(tail,km(r.unit,r.hi-std::max<U>(lim,r.lo-1)));sum=kp(sum,divide(tail,prob));add_count(s.strict_lengths,len-lim);}
     z=kp(z,km(sum,ar));
    }
   }
   f[i]=divide(z,Z);
  }
  total=kt(total,f[0]);W actual=W(K)*sizeof(Hazard)+W(V.capacity())*sizeof(Run)+X.stats.named+W(donor.capacity())*sizeof(UI)+W(f.capacity())*sizeof(R);if(actual>mem)throw std::length_error("hazard actual payload");s.named=std::max(s.named,U(actual));add_count(s.docs,1);add_count(s.events,L);
 }
 s.relative=s.paid=total;for(auto*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("hazard fee");p->e=I(e);}
 s.seconds=elapsed(X.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"hazard score: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
