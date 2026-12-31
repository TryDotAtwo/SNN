// Proper causal arbitrary-span prefix direct gate: every nonempty prefix of
// the actual prior recurrence span is offered, not just dictionary words.
// Uniform conditional length is an explicit symmetric model control.
// All unavailable lengths still pay normalization; exact strict-prefix sums.
#include "phase102_causal_provider.cpp"
namespace prefix_provider {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using neutral_lift::divide;
struct Stats{R relative,paid;U docs,events,span_events,offered_lengths,matched_lengths,strict_lengths,named;double seconds;};
// Bounded native arithmetic is a resource contract, never modular wrap.
static W mul(W a,W b){if(b && a>(~W(0))/b)throw std::length_error("prefix ticket product cap");return a*b;}
static void add_count(U&v,U q){if(q>std::numeric_limits<U>::max()-v)throw std::length_error("prefix telemetry cap");v+=q;}

extern "C" int prefix_provider_run(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,U pn,U pd,I fee,U mem,double seconds,Stats*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!wd||!dd||!wn||!pd)throw std::invalid_argument("prefix packet");
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("prefix offsets");
 auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
 Dynamic X(m,raw,n,std::array<Program,1>{Program{prog,wn}}.data(),1,wd,mem,seconds);
 Stats s{};R total=one();W den=mul(mul(wd,dd),pd),wr=mul(mul(wn,dd),pd),dr=mul(mul(dn,wd),pd),ar=mul(mul(wd,dd),pn);
 std::vector<UI> donor;std::vector<R> f;
 for(U d=0;d<docs;d++){X.r.check();U a=off[d],b=off[d+1],L=b-a;X.build(a,b);
   W need=W(X.stats.named)+W(std::max<U>(donor.capacity(),L))*sizeof(UI)+W(std::max<U>(f.capacity(),L+1))*sizeof(R);if(need>mem)throw std::length_error("prefix projected payload");donor.resize(L);std::fill(X.lastnode.begin(),X.lastnode.end(),dynamic_provider::missing);std::fill(X.lastrow.begin(),X.lastrow.end(),dynamic_provider::missing);
   for(U i=0;i<L;i++){UI st=X.states[i],row=X.r.m.N[st].emit;donor[i]=prog==0?X.lastnode[st]:X.lastrow[row];X.lastnode[st]=UI(i);X.lastrow[row]=UI(i);}
   f.assign(L+1,R{});f[L]=one();
   for(U i=L;i;){--i;if((i&4095)==0)X.r.check();auto&e=X.ev[i];R Z=kp(ki(den),km(e.expected,wr)),z=km(f[i+1],den);
    if(e.length){Z=kp(Z,ki(dr));if(e.compatible.lo.m){R q=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));if(i+e.length<=L)q=kt(q,f[i+e.length]);z=kp(z,q);}}
    UI j=donor[i];if(j!=dynamic_provider::missing&&pn){U len=i-j,lim=std::min<U>(len,L-i);add_count(s.span_events,1);add_count(s.offered_lengths,len);Z=kp(Z,ki(ar));
      R prob=one(),sum{};U k=0;
      for(;k<lim&&raw[a+j+k]==raw[a+i+k];k++){
        prob=kt(prob,X.r.prob(X.states[i+k],raw[a+i+k]));sum=kp(sum,divide(f[i+k+1],prob));add_count(s.matched_lengths,1);
      }
      if(k==lim&&lim==L-i&&len>lim){U extra=len-lim;add_count(s.strict_lengths,extra);sum=kp(sum,km(divide(one(),prob),extra));}
      z=kp(z,divide(km(sum,ar),ki(len)));
    }
    f[i]=divide(z,Z);
   }
   total=kt(total,f[0]);W actual=W(X.stats.named)+W(donor.capacity())*sizeof(UI)+W(f.capacity())*sizeof(R);if(actual>mem)throw std::length_error("prefix gate payload");s.named=std::max(s.named,U(actual));add_count(s.docs,1);add_count(s.events,L);
 }
 s.relative=s.paid=total;for(auto*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("prefix fee");p->e=I(e);}
 s.seconds=elapsed(X.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"prefix provider: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
