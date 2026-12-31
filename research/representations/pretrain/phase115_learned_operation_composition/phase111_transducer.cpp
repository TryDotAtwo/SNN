// Direct learned nonidentity shared transducer cell on a causal prior donor.
// One cell a->b replaces every occurrence, unavailable when a absent.
#include "phase109_direct_provider.cpp"
namespace transducer {
using dynamic_provider::Dynamic;using dynamic_provider::Program;using dynamic_provider::missing;using neutral_lift::divide;
struct Term{U start,end;R probability,ratio,doob;};
struct Debit{R M,E;U opportunities=0;};
struct Prep{U docs,events,available,complete_terms,strict_terms,tail_terms,named;double seconds;};
struct Score{R relative,paid;U docs,events,available,complete,strict,named;double seconds;};
class Source{
 public:
 Dynamic X;const uint8_t*raw;U n,wd,wn,dn,dd,program;W den,wr,dr;
 std::vector<UI>donor,last;std::vector<R>f,g,G,Z,arc;
 Source(frozen_context::Model&m,const uint8_t*x,U N,U p,U u,U v,U a,U b,U mem,double sec):
 X(m,x,N,std::array<Program,1>{Program{p,u}}.data(),1,v,mem,sec),raw(x),n(N),wd(v),wn(u),dn(a),dd(b),program(p),den(W(v)*b),wr(W(u)*b),dr(W(a)*v){
  if(!u||!v||!b)throw std::invalid_argument("transducer old gate");last.resize(p?m.F.size():m.N.size());
 }
 U L=0;U off=0;
 void build(U a,U b,bool ledger){
  off=a;L=b-a;X.build(a,b);donor.assign(L,missing);std::fill(last.begin(),last.end(),missing);
  Z.assign(L,R{});arc.assign(L,R{});
  for(U i=0;i<L;i++){
   UI s=X.states[i],key=program?X.r.m.N[s].emit:s,j=last[key];last[key]=UI(i);auto&e=X.ev[i];Z[i]=kp(ki(den),km(e.expected,wr));
   if(!e.length)continue;if(j==missing||j+e.length>i)throw std::logic_error("transducer causal donor");
   donor[i]=UI(a+j);Z[i]=kp(Z[i],ki(dr));
   if(e.compatible.lo.m)arc[i]=kp(km(e.compatible,wr),km(divide(e.compatible,e.expected),dr));
  }
  if(!ledger)return;
  f.assign(L+1,R{});f[L]=one();for(U i=L;i;){--i;R p=km(f[i+1],den);if(arc[i].lo.m){U l=X.ev[i].length;p=kp(p,kt(arc[i],i+l<=L?f[i+l]:one()));}f[i]=divide(p,Z[i]);}
  G.assign(L+1,R{});G[0]=one();for(U i=0;i<L;i++)G[i+1]=kt(G[i],divide(ki(den),Z[i]));
  g.assign(L+1,R{});g[0]=one();for(U i=0;i<L;i++){R q=divide(g[i],Z[i]);g[i+1]=kp(g[i+1],km(q,den));if(arc[i].lo.m&&i+X.ev[i].length<=L)g[i+X.ev[i].length]=kp(g[i+X.ev[i].length],kt(q,arc[i]));}
 }
 W named()const{return W(X.stats.named)+W(donor.capacity()+last.capacity())*sizeof(UI)+W(f.capacity()+g.capacity()+G.capacity()+Z.capacity()+arc.capacity())*sizeof(R);}
};
struct Handle{
 Source S;std::vector<std::vector<Term>>pairs,tail;std::array<Debit,256>debit{};std::array<R,65536>D{};std::array<R,256>Dt{};Prep st{};W term_capacity=0;U mem;
 Handle(frozen_context::Model&m,const uint8_t*x,U N,U p,U u,U v,U a,U b,U memory,double sec):
 S(m,x,N,p,u,v,a,b,memory,sec),pairs(65536),tail(256),mem(memory){
  if(N>=missing)throw std::length_error("transducer global index");
 }
 W named()const{return S.named()+W(pairs.capacity()+tail.capacity())*sizeof(std::vector<Term>)+term_capacity*sizeof(Term)+sizeof(debit)+sizeof(D)+sizeof(Dt);}
 void push(std::vector<Term>&v,const Term&t){U before=v.capacity();if(v.size()==before){W want=before?W(before)*2:1;if(named()+want*sizeof(Term)>mem||want>SIZE_MAX/sizeof(Term))throw std::length_error("transducer term cap");v.reserve(size_t(want));term_capacity+=v.capacity()-before;}v.push_back(t);}
 void term(U i,unsigned a,unsigned b,bool unknown){
  U l=std::min<U>(S.X.ev[i].length,S.L-i),j=i+l;R base_obs=S.X.probability(S.X.states[i],S.off+i,l),inv=divide(one(),base_obs);
  R oldpath=divide(S.G[j],S.G[i]),p=divide(kt(S.g[i],kt(oldpath,S.f[j])),S.f[0]);
  R r=divide(km(inv,S.den),kt(S.Z[i],oldpath)),doob=divide(kt(inv,S.f[j]),S.f[i]);
  Term t{S.off+i,S.off+j,p,r,doob};R d=kt(p,r);
  if(unknown){push(tail[a],t);Dt[a]=kp(Dt[a],d);++st.tail_terms;}
  else{U k=a*256+b;push(pairs[k],t);D[k]=kp(D[k],d);if(j==S.L&&l<S.X.ev[i].length)++st.strict_terms;else ++st.complete_terms;}
 }
 void doc(U a,U b){
  S.build(a,b,true);U L=S.L;
  for(U i=0;i<L;i++){
   if((i&2047)==0)S.X.r.check();UI j=S.donor[i];if(j==missing)continue;U len=S.X.ev[i].length,seen=std::min<U>(len,L-i);++st.available;
   auto w=S.raw+j;auto y=S.raw+a+i;std::array<bool,256>has{},seen_a{};std::array<uint8_t,256>chars{};U nch=0;
   for(U k=0;k<len;k++)if(!has[w[k]]){has[w[k]]=true;chars[nch++]=w[k];}
   R M=divide(kt(S.g[i],S.f[i]),S.f[0]),E=divide(km(M,S.den),S.Z[i]);
   for(U ix=0;ix<nch;ix++){unsigned c=chars[ix];debit[c].M=kp(debit[c].M,M);debit[c].E=kp(debit[c].E,E);++debit[c].opportunities;}
   int x=-1,z=-1;bool good=true;
   for(U k=0;k<seen;k++){seen_a[w[k]]=true;if(w[k]==y[k])continue;if(x<0){x=w[k];z=y[k];}else if(x!=w[k]||z!=y[k]){good=false;break;}}
   if(!good)continue;
   if(x>=0){for(U k=0;k<seen;k++)if((w[k]==x?z:w[k])!=y[k]){good=false;break;}if(good)term(i,x,z,false);}
   else if(seen<len){for(U ix=0;ix<nch;ix++){unsigned c=chars[ix];if(!seen_a[c])term(i,c,0,true);}}
  }
  W a0=named();if(a0>mem)throw std::length_error("transducer actual named cap");st.named=std::max(st.named,U(a0));++st.docs;st.events+=L;
 }
};
extern "C" void* transducer_prepare(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,U mem,double seconds,Prep*out,int*rc)noexcept{
 try{if(!model||!out||!rc||!off||!docs||off[0]||off[docs]!=n)throw std::invalid_argument("transducer packet");
  for(U j=0;j<docs;j++)if(off[j]>off[j+1]||off[j+1]>n)throw std::invalid_argument("transducer offsets");
  auto h=std::make_unique<Handle>(*static_cast<frozen_context::Model*>(model),static_cast<const uint8_t*>(raw0),n,prog,wn,wd,dn,dd,mem,seconds);
  for(U j=0;j<docs;j++){h->S.X.r.check();h->doc(off[j],off[j+1]);}
  h->st.seconds=elapsed(h->S.X.r.start);*out=h->st;*rc=0;return h.release();
 }catch(const std::exception&e){fprintf(stderr,"transducer prepare: %s\n",e.what());if(rc)*rc=2;return nullptr;}catch(...){if(rc)*rc=3;return nullptr;}
}
extern "C" void transducer_free(void*p)noexcept{delete static_cast<Handle*>(p);}
extern "C" int transducer_summary(void*p,Debit*d,R*D,U*counts)noexcept{
 try{auto&h=*static_cast<Handle*>(p);std::copy(h.debit.begin(),h.debit.end(),d);for(unsigned a=0;a<256;a++)for(unsigned b=0;b<256;b++){U k=a*256+b;D[k]=a==b?R{}:kp(h.D[k],h.Dt[a]);counts[k]=a==b?0:h.pairs[k].size()+h.tail[a].size();}return 0;}catch(...){return 2;}
}
extern "C" int transducer_terms(void*p,unsigned a,unsigned b,Term*out,U n)noexcept{
 try{if(a>=256||b>=256||a==b)throw std::invalid_argument("pair");auto&h=*static_cast<Handle*>(p);auto&v=h.pairs[a*256+b];auto&w=h.tail[a];if(n!=v.size()+w.size())throw std::invalid_argument("term count");std::merge(v.begin(),v.end(),w.begin(),w.end(),out,[](auto x,auto y){return x.start<y.start;});return 0;}catch(...){return 2;}
}
extern "C" int transducer_score(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,unsigned aa,unsigned bb,U tn,U td,I fee,U mem,double seconds,Score*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||aa>=256||bb>=256||aa==bb||!td||n>=missing)throw std::invalid_argument("transducer score packet");
  for(U j=0;j<docs;j++)if(off[j]>off[j+1]||off[j+1]>n)throw std::invalid_argument("transducer score offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);Source S(m,raw,n,prog,wn,wd,dn,dd,mem,seconds);if(td>~W(0)/S.den||tn>~W(0)/S.den)throw std::length_error("transducer common coefficient");Score st{};R total=one();std::vector<R>f;
  for(U d=0;d<docs;d++){S.X.r.check();S.build(off[d],off[d+1],false);U L=S.L;f.assign(L+1,R{});f[L]=one();
   for(U i=L;i;){--i;if((i&4095)==0)S.X.r.check();R Z=km(S.Z[i],td),z=km(f[i+1],S.den*td);
    auto&e=S.X.ev[i];if(S.arc[i].lo.m)z=kp(z,km(kt(S.arc[i],i+e.length<=L?f[i+e.length]:one()),td));
    UI j=S.donor[i];if(j!=missing&&tn&&std::memchr(raw+j,aa,e.length)){++st.available;Z=kp(Z,ki(S.den*tn));U l=std::min<U>(e.length,L-i);bool good=true;
     for(U k=0;k<l;k++){unsigned c=raw[j+k];if((c==aa?bb:c)!=raw[S.off+i+k]){good=false;break;}}
     if(good){R inv=divide(one(),S.X.probability(S.X.states[i],S.off+i,l)),q=km(inv,S.den*tn);if(l==e.length){++st.complete;q=kt(q,f[i+l]);}else ++st.strict;z=kp(z,q);}
    }f[i]=divide(z,Z);
   }total=kt(total,f[0]);W named=S.named()+W(f.capacity())*sizeof(R);if(named>mem)throw std::length_error("transducer score cap");st.named=std::max(st.named,U(named));++st.docs;st.events+=L;
  }st.relative=st.paid=total;for(auto*p:{&st.paid.lo,&st.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("transducer fee");p->e=I(e);}
  st.seconds=elapsed(S.X.r.start);*out=st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"transducer score: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
