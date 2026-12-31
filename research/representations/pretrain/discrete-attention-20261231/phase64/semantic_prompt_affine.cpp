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
int main(int argc,char**argv){
 try{
  if(argc!=7)throw std::invalid_argument("packet named_budget exact_mode exact_raw_step_cap seconds expected_heads");
  auto begin=Clock::now();auto w=read(argv[1]);bool gen=w.compare(0,4,"SPA1")==0;if(gen)w.replace(0,4,"SPP1");PacketRead D(w);
  Param B=Param::parse(D.field());U a=D.u(),b=D.u();if(!a||!b)throw std::invalid_argument("semantic gate");checked(W(a)+b);
  auto words=[&](){U n=D.u();if(!n||n>w.size())throw std::invalid_argument("word count");std::vector<std::string>V;for(U j=0;j<n;j++)V.push_back(D.field());return V;};
  auto native=words();Candidates NC(native);Candidates C(gen?words():native);C.root=NC.root;C.suffix=NC.suffix;
  ExposurePlan M(C,native);U n=C.word.size(),cases=D.u(),mem=std::stoull(argv[2]),mode=std::stoull(argv[3]),cap=std::stoull(argv[4]),heads=std::stoull(argv[6]);double secs=std::stod(argv[5]);
  if(mode>2||!mem||!heads||secs<=0||cases>w.size())throw std::invalid_argument("resource contract");
  U exwork=0,affine_count=0;
  for(U t=0;t<cases;t++){
   auto X=read_general(D,C,native.size());U H=checked(W(X.prompt.size())+C.depth),L=std::min(H,B.K);
   // Need all earlier activations absent and no new activation in
   // candidate interior. Future parser eligibility and spelling bank
   // must be common across heads for exposure reuse.
   bool guard=X.pre.empty()&&std::all_of(X.branch.begin(),X.branch.end(),[](auto&x){return x.first==0;});
   W aff_work=W(X.prompt.size())+M.state_advances+W(heads)*(M.comparable+4*n);
   W full_work=W(heads)*(2*(W(X.prompt.size())+C.N.size()-1)+4*n);
   // Named added native continuation stack and exposure response records.
   W extra=W(C.depth+4)*M.active_max*(W(L+3)*sizeof(R)+sizeof(U))+W(M.comparable)*(2*sizeof(R)+sizeof(U))+W(n)*4*sizeof(R);
   std::optional<Layout> al;if(guard&&aff_work<=full_work&&extra<mem)try{al=layout(B,C,X.prompt.size(),mem-U(extra));}catch(const std::length_error&){}
   bool affine=bool(al);affine_count+=affine;Layout l=affine?*al:layout(B,C,X.prompt.size(),mem);
   const Offer*o=X.branch.count(0)?&X.branch.at(0):nullptr;
   std::vector<bool>all(n,true),keep(n,mode==2);std::vector<Result<R>>r;ExposureResult<R>E;RunStat A;
   if(affine){Ordinary<R>Z(B,C,M,H,l,secs,begin);E=Z.run(X,all);r=combine(E,o,a,b,all);A={Z.steps,Z.active_steps,Z.S.peak_payload,Z.journal_peak,l.shared};}
   else{Pair<R>Z(B,C,a,b,H,l,secs,begin);r=Z.run(X,all);A={Z.bytes,checked(2*W(Z.bytes)),Z.S.peak_payload,Z.journal_peak,l.shared};}
   auto k0=possible(r,0),k1=possible(r,1);
   if(mode==1&&(k0.size()>1||k1.size()>1)){for(U j:k0)keep[j]=true;for(U j:k1)keep[j]=true;}
   auto mask=C.mask(keep);U est=X.prompt.size();for(U j=1;j<mask.size();j++)est+=mask[j];
   bool ex=false;std::vector<Result<Q>>q;ExposureResult<Q>F;RunStat AX;
   // Conservative named exact value bound scaled for possible additional
   // native response and active state records. No claim hard GMP scratch.
   W eq=exact_named_upper(B,C,X,H);
   if(affine)eq*=W(2)+M.active_max+M.comparable;
   std::optional<Layout> el;if(eq<mem)try{el=layout(B,C,X.prompt.size(),mem-U(eq));}catch(const std::length_error&){}
   if(mode&&mask[0]&&est<=cap-exwork&&el){
    if(affine){Ordinary<Q>Z(B,C,M,H,*el,secs,begin);F=Z.run(X,keep);q=combine(F,o,a,b,keep);AX={Z.steps,Z.active_steps,Z.S.peak_payload,Z.journal_peak,el->shared};}
    else{Pair<Q>Z(B,C,a,b,H,*el,secs,begin);q=Z.run(X,keep);AX={Z.bytes,checked(2*W(Z.bytes)),Z.S.peak_payload,Z.journal_peak,el->shared};}
    exwork+=AX.steps;ex=true;
    for(U j=0;j<n;j++)if(keep[j])for(U k=0;k<2;k++)if(!encloses(r[j].cyl[k],q[j].cyl[k])||!encloses(r[j].complete[k],q[j].complete[k]))throw std::runtime_error("affine directed enclosure");
    k0=best_exact(q,0,k0);k1=best_exact(q,1,k1);
   }
   std::cout<<"{\"case\":"<<t<<",\"affine_guard\":"<<(guard?"true":"false")<<",\"affine\":"<<(affine?"true":"false")<<",\"root_active\":"<<(o?"true":"false")<<",\"prefix_free_candidates\":"<<(C.prefix_free?"true":"false")<<",\"comparable_pairs\":"<<M.comparable<<",\"native_active_max\":"<<M.active_max<<",\"source_steps\":"<<A.steps<<",\"ordinary_state_steps\":"<<A.state_steps<<",\"source_peak\":"<<A.source<<",\"journal_peak\":"<<A.journal<<",\"shared\":"<<(A.shared?"true":"false")<<",\"exact\":"<<(ex?"true":"false")<<",\"exact_steps\":"<<AX.steps<<",\"resolved\":"<<((ex||(k0.size()==1&&k1.size()==1))?"true":"false")<<",\"base_best\":";ints(k0);std::cout<<",\"semantic_best\":";ints(k1);
   std::cout<<",\"scores\":[";
   for(U j=0;j<n;j++){
    if(j)std::cout<<",";std::cout<<"{\"base\":";printR(r[j].cyl[0]);std::cout<<",\"semantic\":";printR(r[j].cyl[1]);std::cout<<",\"base_complete\":";printR(r[j].complete[0]);std::cout<<",\"semantic_complete\":";printR(r[j].complete[1]);
    if(mode==2&&ex){std::cout<<",\"exact_base\":";printQ(q[j].cyl[0]);std::cout<<",\"exact_semantic\":";printQ(q[j].cyl[1]);std::cout<<",\"exact_base_complete\":";printQ(q[j].complete[0]);std::cout<<",\"exact_semantic_complete\":";printQ(q[j].complete[1]);}
    std::cout<<"}";
   }
   std::cout<<"]";
   if(affine){std::cout<<",\"exposures\":";exposure_json(E,all,native.size(),bool(o));if(ex){std::cout<<",\"exact_exposures\":";exposure_json(F,keep,native.size(),bool(o));}}
   std::cout<<"}"<<std::endl;
  }
  if(D.p!=w.size())throw std::runtime_error("packet trailing");std::cout<<"{\"cases\":"<<cases<<",\"affine_cases\":"<<affine_count<<",\"exact_steps\":"<<exwork<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

