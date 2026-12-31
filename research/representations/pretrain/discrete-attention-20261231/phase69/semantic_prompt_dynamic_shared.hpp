#pragma once
// General single-semantic-onset affine fresh-prompt exposure compiler.
// Separate from frozen TEST scorer. Reuse exact source rollback/numeric API.
#include "semantic_prompt_affine_base.hpp" // generated unchanged core, no frozen main

// Native spelling bank and candidate cylinders need not be the same.
// Comparable prefix pairs are the only nonzero semantic exposures.
struct ExposurePlan{
 const Candidates&C;const std::vector<std::string>&native;
 std::vector<std::vector<std::pair<U,bool>>>starts; // at terminal: candidate prefix of native, equal?
 std::vector<std::vector<U>>ends; // native word completes at this trie node
 U active_max=0,comparable=0;W state_advances=0;
 ExposurePlan(const Candidates&C,const std::vector<std::string>&native):C(C),native(native),starts(C.N.size()),ends(C.N.size()){
  for(U j=0;j<native.size();j++){
   U p=0,k=0;const auto&w=native[j];
   for(;k<w.size();k++){
    auto i=C.N[p].child.find(uint8_t(w[k]));if(i==C.N[p].child.end())break;p=i->second;
    if(C.N[p].term>=0)starts[p].push_back({j,k+1==w.size()});
   }
   if(k==w.size())ends[p].push_back(j);
  }
  std::vector<std::pair<U,U>>S{{0,0}};
  while(!S.empty()){
   auto [j,n]=S.back();S.pop_back();
   if(C.N[j].term>=0)comparable=checked(W(comparable)+n+starts[j].size());
   n=checked(W(n)+ends[j].size());active_max=std::max(active_max,n);
   for(auto p:C.N[j].child){state_advances+=W(2)+n;S.push_back({p.second,n});}
  }
 }
};
template<class P>struct NativeResponse{U id;P cyl,complete;};
template<class P>struct Exposure{
 P pending,boundary,pending_complete,boundary_complete;
 std::vector<NativeResponse<P>>native;
};
template<class P>struct ExposureResult{P launch_boundary;std::vector<Exposure<P>>E;};
template<class P>struct Ordinary{
 using N=Num<P>;
 const Param&B;const Candidates&C;const ExposurePlan&M;U L;Shared S;
 U steps=0,active_steps=0,journal=0,journal_peak=0;double budget;Clock::time_point begun;
 Ordinary(const Param&B,const Candidates&C,const ExposurePlan&M,U H,Layout q,double s,Clock::time_point t):B(B),C(C),M(M),L(std::min(H,B.K)),S(B,H,q.cap,q.ring,!q.shared,q.shared?1:0,H),budget(s),begun(t){}
 void advance(unsigned c,const std::vector<State<P>*>&A){
  if(elapsed(begun)>budget)throw std::runtime_error("affine prompt deadline");
  S.prepare();U t=S.t;P base=N::base(S,c);std::vector<CF>F(L);
  if(t&&B.b)F[0]=S.extension(0,c);
  for(U i=1;i<L&&i<=t;i++){bool on=false;for(auto*v:A)if(N::nz(v->copy[i])){on=true;break;}if(on)F[i]=S.extension(i,c);}
  for(auto*v:A){
   P l=N::mulv(t&&B.b?N::odds(v->A,B.a,B.T):v->A,base),a=l,z=l;
   std::vector<P>Qp(L+1);
   auto add=[&](U i,const P&x){const CF&r=F[i];if(r.count)a=N::addv(a,N::odds(x,r.count,1));if(r.total)z=N::addv(z,N::odds(x,r.total,1));
    if(r.total>r.count){if(i+1>=L)throw std::runtime_error("copy age");Qp[i+1]=x;}};
   if(t&&B.b&&N::nz(v->A))add(0,N::odds(N::odds(v->A,B.b,B.T),1,intervals(t,B.K)));
   for(U i=1;i<L&&i<=t;i++)if(N::nz(v->copy[i]))add(i,v->copy[i]);
   v->A=std::move(a);v->T=std::move(z);v->copy.swap(Qp);
  }
  S.append(c);steps++;active_steps+=A.size();
 }
 static U value_payload(const State<P>&v){
  W z=0;
  if constexpr(std::is_same_v<P,R>)z=2*sizeof(R)+W(v.copy.capacity()+v.sem.capacity())*sizeof(R);
  else {auto f=[&](const Q&q){z+=sizeof(Q)+(mpz_sizeinbase(q.n.get_mpz_t(),2)+mpz_sizeinbase(q.d.get_mpz_t(),2)+7)/8;};f(v.A);f(v.T);for(auto&q:v.copy)f(q);for(auto&q:v.sem)f(q);}
  return checked(z);
 }
 ExposureResult<P>run(const RawCase&X,const std::vector<bool>&keep){
  // Runtime guard is part of the law, not a statistical assumption.
  if(!X.pre.empty()||std::any_of(X.branch.begin(),X.branch.end(),[](auto&p){return p.first!=0;}))throw std::invalid_argument("affine guard");
  State<P>prefill(L,1);for(unsigned char c:X.prompt)advance(c,{&prefill});
  P normalizer=prefill.T;ExposureResult<P>out{N::ratio_v(prefill.A,normalizer),std::vector<Exposure<P>>(C.word.size())};
  State<P>B0(L,1),U0(L,1);B0.A=B0.T=prefill.A;U0.A=U0.T=N::zero();U0.copy.swap(prefill.copy);
  // Pending T at root never enters recurrence: no signed subtraction.
  std::vector<std::pair<U,State<P>>>V;auto mask=C.mask(keep);
  auto dfs=[&](auto&&self,U j)->void{
   if(C.N[j].term>=0&&keep[C.N[j].term]){
    auto&e=out.E[C.N[j].term];e.pending=N::ratio_v(U0.T,normalizer);e.boundary=N::ratio_v(B0.T,normalizer);
    e.pending_complete=N::ratio_v(U0.A,normalizer);e.boundary_complete=N::ratio_v(B0.A,normalizer);
    for(auto x:M.starts[j])e.native.push_back({x.first,N::onev(),x.second?N::onev():N::zero()});
    for(auto&x:V)e.native.push_back({x.first,x.second.T,x.second.A});
    std::sort(e.native.begin(),e.native.end(),[](auto&a,auto&b){return a.id<b.id;});
   }
   size_t before=V.size();
   for(U h:M.ends[j])V.emplace_back(h,State<P>(L,1));
   for(auto p:C.N[j].child)if(mask[p.second]){
    Undo u(S,p.first);U z=checked(W(u.payload())+value_payload(B0)+value_payload(U0));for(auto&x:V)z=checked(W(z)+value_payload(x.second)+sizeof(U));
    journal+=z;journal_peak=std::max(journal_peak,journal);
    auto bs=B0,us=U0;auto vs=V;std::vector<State<P>*>A{&B0,&U0};
    for(auto&x:V)A.push_back(&x.second);
    advance(p.first,A);self(self,p.second);u.restore();B0=std::move(bs);U0=std::move(us);V=std::move(vs);journal-=z;
   }
   V.erase(V.begin()+before,V.end());
  };dfs(dfs,0);
  if(S.t!=X.prompt.size()||journal)throw std::runtime_error("affine rollback");
  return out;
 }
};
template<class P>static std::vector<Result<P>>combine(const ExposureResult<P>&E,const Offer*q,U a,U b,const std::vector<bool>&keep){
 using N=Num<P>;U d=checked(W(a)+b);std::vector<Result<P>>out(E.E.size());
 for(U j=0;j<E.E.size();j++)if(keep[j]){
  auto&e=E.E[j];auto&r=out[j];r.cyl[0]=N::addv(e.pending,e.boundary);r.complete[0]=N::addv(e.pending_complete,e.boundary_complete);
  if(!q){r.cyl[1]=r.cyl[0];r.complete[1]=r.complete[0];continue;}
  P h=N::zero(),hc=N::zero();
  for(auto&v:e.native){P p=N::offer(*q,v.id);h=N::addv(h,N::mulv(p,v.cyl));hc=N::addv(hc,N::mulv(p,v.complete));}
  P g=N::odds(E.launch_boundary,b,d);
  r.cyl[1]=N::addv(N::addv(e.pending,N::odds(e.boundary,a,d)),N::mulv(g,h));
  r.complete[1]=N::addv(N::addv(e.pending_complete,N::odds(e.boundary_complete,a,d)),N::mulv(g,hc));
 }
 return out;
}
template<class P>static void show(const P&x){if constexpr(std::is_same_v<P,R>)printR(x);else printQ(x);}
template<class P>static void exposure_json(const ExposureResult<P>&E,const std::vector<bool>&keep,U width,bool active){
 std::cout<<"{\"native_width\":"<<width<<",\"active\":"<<(active?"true":"false")<<",\"launch_boundary\":";show(E.launch_boundary);std::cout<<",\"rows\":[";
 for(U j=0;j<E.E.size();j++){
  if(j)std::cout<<",";if(!keep[j]){std::cout<<"null";continue;}const auto&e=E.E[j];
  std::cout<<"{\"pending\":";show(e.pending);std::cout<<",\"boundary\":";show(e.boundary);
  std::cout<<",\"pending_complete\":";show(e.pending_complete);std::cout<<",\"boundary_complete\":";show(e.boundary_complete);std::cout<<",\"native\":[";
  for(U k=0;k<e.native.size();k++){if(k)std::cout<<",";const auto&v=e.native[k];std::cout<<"["<<v.id<<",";show(v.cyl);std::cout<<",";show(v.complete);std::cout<<"]";}std::cout<<"]}";
 }
 std::cout<<"]}";
}
static RawCase read_general(PacketRead&D,const Candidates&C,U native){
 RawCase X;X.prompt=D.field();
 auto table=[&](std::map<U,Offer>&M,U limit){U n=D.u();if(n>limit)throw std::runtime_error("launch count");U last=0;
  for(U i=0;i<n;i++){U t=D.u();if(t>=limit||(i&&t<=last))throw std::runtime_error("launch index");last=t;Offer R;Q z;
   for(U j=0;j<native;j++){Q q=D.rational();R.r.push_back(outwardQ(q));z=qplus(z,q);R.q.push_back(std::move(q));}
   if(cmpQ(z,Q(1,1)))throw std::runtime_error("proper full semantic law");M.emplace(t,std::move(R));}
 };
 table(X.pre,X.prompt.size());table(X.branch,C.N.size());return X;
}
struct RunStat{U steps=0,state_steps=0,source=0,journal=0;bool shared=false;};
