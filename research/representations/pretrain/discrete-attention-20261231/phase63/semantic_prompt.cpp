// Shared fresh-prompt cylinder scorer for frozen SMP1 full causal offers.
// One source/PPM prefill per numeric pass; prefix-tree branch rollback.
// No answer labels or matched future launch filter in packet.
#define PPM_CIC_NO_MAIN
#include "ppm_cic_online.cpp"
#undef PPM_CIC_NO_MAIN
#include <map>
#include <set>
#include <optional>
#include <type_traits>
#include <iomanip>
struct PacketRead{
 const std::string&w;size_t p=0;
 explicit PacketRead(const std::string&x):w(x){if(w.compare(0,4,"SPP1"))throw std::invalid_argument("SPP1");p=4;}
 U u(){return Param::var(w,p);}
 std::string field(){U n=u();if(n>w.size()-p)throw std::runtime_error("packet field");auto s=w.substr(p,n);p+=n;return s;}
 Big integer_field(){auto s=field();if(s.empty()||(s.size()>1&&s[0]=='0'))throw std::runtime_error("integer field");for(char c:s)if(c<'0'||c>'9')throw std::runtime_error("integer digit");Big x;if(x.set_str(s,10))throw std::runtime_error("integer parse");return x;}
 Q rational(){Big a=integer_field(),b=integer_field();Q q(a,b);if(q.n!=a||q.d!=b)throw std::runtime_error("nonprimitive probability");return q;}
};
static R outwardQ(const Q&x){
 if(!x.n)return {};
 long long e=static_cast<long long>(mpz_sizeinbase(x.n.get_mpz_t(),2))-static_cast<long long>(mpz_sizeinbase(x.d.get_mpz_t(),2));
 Big a=x.n,b=x.d;if(e>=0)b<<=e;else a<<=-e;if(a<b)e--;
 // n/d * 2^(63-e) in [2^63,2^64).
 a=x.n;b=x.d;I j=63-e;if(j>=0)a<<=j;else b<<=-j;
 Big k=a/b,r=a%b;if(k< (Big(1)<<63)||k>=(Big(1)<<64))throw std::runtime_error("normalized rational");
 U z=k.get_ui();S lo{z,e-63},hi=lo;if(r!=0){if(z==UINT64_MAX)hi={U(1)<<63,e-62};else hi.m++;}
 R v{lo,hi};if(!encloses(v,x))throw std::runtime_error("directed rational");return v;
}
struct Offer{std::vector<Q>q;std::vector<R>r;};
struct RawCase{std::string prompt;std::map<U,Offer>pre,branch;};
struct TrieNode{std::map<unsigned,U>child;I term=-1;U depth=0;};
struct Candidates{
 std::vector<std::string>word;std::vector<TrieNode>N{TrieNode{}};U depth=0;bool prefix_free=true;
 std::vector<std::pair<unsigned,U>>suffix{{0,0}};std::vector<U>root;
 explicit Candidates(std::vector<std::string>w):word(std::move(w)){
  std::map<std::pair<unsigned,U>,U>intern;
  if(word.empty())throw std::invalid_argument("candidate bank");
  for(U j=0;j<word.size();j++){
   const auto&s=word[j];if(s.empty())throw std::invalid_argument("nonempty candidate");depth=std::max<U>(depth,s.size());U p=0;
   for(unsigned char c:s){auto it=N[p].child.find(c);if(it==N[p].child.end()){U k=N.size();N[p].child[c]=k;TrieNode v;v.depth=N[p].depth+1;N.push_back(std::move(v));p=k;}else p=it->second;}
   if(N[p].term>=0)throw std::invalid_argument("candidate duplicate");N[p].term=j;
   U k=0;for(auto it=s.rbegin();it!=s.rend();++it){auto a=std::make_pair(unsigned(uint8_t(*it)),k);auto h=intern.find(a);if(h==intern.end()){U z=suffix.size();intern[a]=z;suffix.push_back(a);k=z;}else k=h->second;}root.push_back(k);
  }
  for(const auto&n:N)if(n.term>=0&&!n.child.empty())prefix_free=false;
 }
 std::vector<bool> mask(const std::vector<bool>&keep)const{
  std::vector<bool>v(N.size());for(size_t i=N.size();i-->0;){if(N[i].term>=0)v[i]=keep[N[i].term];for(auto a:N[i].child)v[i]=v[i]||v[a.second];}return v;
 }
};
static RawCase read_case(PacketRead&D,const Candidates&C){
 RawCase X;X.prompt=D.field();
 auto table=[&](std::map<U,Offer>&M,U limit){U n=D.u();if(n>limit)throw std::runtime_error("launch count");U last=0;
  for(U i=0;i<n;i++){U t=D.u();if(t>=limit||(i&&t<=last))throw std::runtime_error("launch index");last=t;Offer R;Q s;
   for(U j=0;j<C.word.size();j++){Q q=D.rational();R.r.push_back(outwardQ(q));s=qplus(s,q);R.q.push_back(std::move(q));}
   if(cmpQ(s,Q(1,1)))throw std::runtime_error("proper full semantic law");M.emplace(t,std::move(R));}
 };
 table(X.pre,X.prompt.size());table(X.branch,C.N.size());return X;
}
struct Layout{U cap,ring,upper;bool shared;W scan_proxy,update_proxy;};
static Layout layout(const Param&B,const Candidates&C,U p,U budget,int policy=0){
 U H=checked(W(p)+C.depth),depth=C.depth,sem=C.suffix.size();
 W scan=0,upd=0;auto add=[&](U t){
  if(t){U m=std::min(B.K-1,(t-1)/2);scan+=W(m+1)*(t-m);}
  U q=std::min(B.K,t+1);upd+=W(q)*(q+1)/2+q;
 };
 for(U t=0;t<p;t++)add(t);
 for(U j=1;j<C.N.size();j++)add(p+C.N[j].depth-1);
 // scan: worst raw donor start visits over even unrealized active ages;
 // upd: mandatory shared subtree-count increments. This is a declared
 // source-record work proxy, not limb/byte comparisons or wall prediction.

 U L=std::max(B.D+1,B.K),l=std::min(H,L),k=std::min(H,B.K);W c=W(1)+intervals(H,L),r=ring_bound(k);
 // Named persistent source + rollback journal + interval state payload
 // upper proxy. Not allocator/RSS or exact Big fallback limbs.
 W node_touch=std::min<W>(c,W(1)+W(l)*(l+3)/2);
 W delta=W(k)*(k+1)/2+2*W(k);
 W numeric=W(depth+2)*(2*W(k+1)+2*W(sem)+8)*sizeof(R);
 W su=2*c*sizeof(SharedNode)+2*r*sizeof(Delta)+3*delta*sizeof(Delta)+2*l*sizeof(UI)+W(depth)*(node_touch*sizeof(std::pair<UI,SharedNode>)+l*sizeof(UI)+2*delta*sizeof(Delta))+numeric+H;
 bool shared_ok=c<=UINT32_MAX&&su<=budget;
 W records=std::min<W>(B.arena/sizeof(PRec),W(2)+3*W(B.D+1)*H);
 W du=3*records*sizeof(PRec)+W(depth)*2*(B.D+1)*sizeof(std::pair<UI,PRec>)+W(depth+2)*(B.D+1)+2*W(H)+numeric;
 bool direct_ok=du<=budget;
 if(direct_ok&&(policy==2||(policy==0&&(!shared_ok||scan<=upd))))return {0,0,U(du),false,scan,upd};
 if(shared_ok&&policy!=2)return {U(c),U(r),U(su),true,scan,upd};
 if(direct_ok&&policy!=1)return {0,0,U(du),false,scan,upd};
 throw std::length_error("named source/journal admission");
}
// Reversible raw append. Captures ALL old mutable rows and only one
// possibly expired source-ring frame, then truncates new rows on undo.
struct Undo{
 Shared&S;U t,n,used,drop,recs,raw_len;std::vector<UI>suffix;
 std::vector<std::pair<UI,SharedNode>>nodes;std::vector<std::pair<UI,PRec>>ppm;
 std::optional<Frame>front;std::string hist;
 Undo(Shared&s,unsigned c):S(s),t(s.t),n(s.N.size()),used(s.used()),drop(s.dropped()),recs(s.recent_records),raw_len(s.raw.size()){
  std::vector<UI>v;
  if(s.share){
   if(!s.indexed)throw std::runtime_error("shared rollback ABI");suffix=s.suffix;
   U L=std::min(s.L,t+1);
   for(U j=0;j<L;j++){
    UI p=j?s.suffix[j-1]:0;UI z=s.find(p,c);if(z)v.push_back(z);
    for(;;){v.push_back(p);if(!p)break;p=s.N[p].parent;}
   }
   std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());nodes.reserve(v.size());for(UI p:v)nodes.emplace_back(p,s.N[p]);
   U cut=t+1-std::min(s.K,t+1);
   if(!s.recent.empty()&&s.recent.front().version<=cut)front=s.recent.front();
  }else{
   if(s.indexed)throw std::runtime_error("split unsupported rollback layout");hist=s.hist;
   auto&b=*s.separate;auto p=b.path(s.hist,s.hist.size(),false);
   for(UI j:p){v.push_back(j);for(UI k=b.r[j].count;k;k=b.r[k].edge)if(b.r[k].total==c){v.push_back(k);break;}}
   std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());ppm.reserve(v.size());for(UI j:v)ppm.emplace_back(j,b.r[j]);
  }
 }
 U payload()const{return checked(W(nodes.capacity())*sizeof(nodes[0])+W(ppm.capacity())*sizeof(ppm[0])+W(suffix.capacity())*sizeof(UI)+(front?W(front->d.capacity())*sizeof(Delta):0)+hist.capacity());}
 void restore(){
  if(S.t!=t+1)throw std::runtime_error("rollback order");
  if(S.share){
   if(S.recent.empty()||S.recent.back().version!=t+1)throw std::runtime_error("rollback source frame");
   S.recent.pop_back();if(front)S.recent.push_front(std::move(*front));
   S.recent_records=recs;S.N.resize(n);for(auto a:nodes)S.N[a.first]=a.second;S.suffix.swap(suffix);
   S.logical_used=used;S.logical_drop=drop;
  }else{
   auto&b=*S.separate;b.r.resize(used);b.used=used;b.dropped=drop;for(auto a:ppm)b.r[a.first]=a.second;S.hist.swap(hist);
  }
  S.raw.resize(raw_len);S.t=t;
 }
};
template<class P>struct Num;
template<>struct Num<R>{
 static R zero(){return {};}static R onev(){return one();}static bool nz(R a){return a.hi.m;}static R addv(R a,R b){return plus(a,b);}static R mulv(R a,R b){return times(a,b);}
 static R odds(R a,U n,U d){return rat(a,n,d);}static R base(Shared&s,unsigned c){return s.base_prob(c);}static R offer(const Offer&O,U j){return O.r[j];}
 static R ratio_v(R a,R b){return probRatio(a,b);}
};
template<>struct Num<Q>{
 static Q zero(){return Q();}static Q onev(){return Q(1,1);}static bool nz(const Q&a){return a.n!=0;}static Q addv(const Q&a,const Q&b){return qplus(a,b);}static Q mulv(const Q&a,const Q&b){return qtimes(a,b);}
 static Q odds(const Q&a,U n,U d){return Q(a.n*n,a.d*d);}static Q base(Shared&s,unsigned c){return s.base_exact(c);}static Q offer(const Offer&O,U j){return O.q[j];}
 static Q ratio_v(const Q&a,const Q&b){return Q(a.n*b.d,a.d*b.n);}
};
template<class P>struct State{
 P A=Num<P>::onev(),T=Num<P>::onev();std::vector<P>copy,sem;
 State(U L,U n):copy(L+1),sem(n){}
};
template<class P>struct Result{std::array<P,2>cyl,complete;};
template<class P>struct Pair{
 using N=Num<P>;
 const Param&B;const Candidates&C;U a,b,D,L;Shared S;
 std::array<State<P>,2>V;
 U bytes=0,active=0,journal=0,journal_peak=0,posterior_named_peak=0;double budget;Clock::time_point begun;
 Pair(const Param&B,const Candidates&C,U a,U b,U H,Layout q,double seconds,Clock::time_point st):B(B),C(C),a(a),b(b),D(checked(W(a)+b)),L(std::min(B.K,H)),S(B,H,q.cap,q.ring,!q.shared, q.shared?1:0,H),
 V{State<P>(L,1),State<P>(L,C.suffix.size())},budget(seconds),begun(st){}
 void check_time(){if(elapsed(begun)>budget)throw std::runtime_error("prompt deadline");}
 void advance(unsigned c,const Offer*o){
  check_time();S.prepare();U t=S.t;P base=N::base(S,c);std::vector<CF>F(L);
  for(U i=0;i<L&&i<=t;i++)if((i==0&&t&&B.b)||(i&& (N::nz(V[0].copy[i])||N::nz(V[1].copy[i]))))F[i]=S.extension(i,c);
  for(U k=0;k<2;k++){
   auto&v=V[k];bool on=k&&o;P normal=on?N::odds(v.A,a,D):v.A;
   P l=N::mulv(t&&B.b?N::odds(normal,B.a,B.T):normal,base),A=l,T=l;
   std::vector<P>Pn(L+1),Sn(v.sem.size());
   auto cp=[&](U i,const P&u){const CF&r=F[i];if(r.count)A=N::addv(A,N::odds(u,r.count,1));if(r.total)T=N::addv(T,N::odds(u,r.total,1));
    if(r.total>r.count){if(i+1>=L)throw std::runtime_error("pending horizon");Pn[i+1]=u;}};
   if(t&&B.b)cp(0,N::odds(N::odds(normal,B.b,B.T),1,intervals(t,B.K)));
   for(U i=1;i<L&&i<=t;i++)if(N::nz(v.copy[i]))cp(i,v.copy[i]);
   if(k){
    auto W=v.sem;
    if(on){active++;P g=N::odds(v.A,b,D);for(U j=0;j<C.root.size();j++)W[C.root[j]]=N::addv(W[C.root[j]],N::mulv(g,N::offer(*o,j)));}
    for(U j=1;j<W.size();j++)if(N::nz(W[j])&&C.suffix[j].first==c){U h=C.suffix[j].second;T=N::addv(T,W[j]);if(h)Sn[h]=N::addv(Sn[h],W[j]);else A=N::addv(A,W[j]);}
   }
   v.A=std::move(A);v.T=std::move(T);v.copy.swap(Pn);v.sem.swap(Sn);
  }
  S.append(c);bytes++;
 }
 U state_payload()const{
  W z=0;for(const auto&v:V){
   if constexpr(std::is_same_v<P,R>)z+=2*sizeof(R)+W(v.copy.capacity()+v.sem.capacity())*sizeof(R);
   else {auto charge=[&](const Q&q){z+=sizeof(Q)+(mpz_sizeinbase(q.n.get_mpz_t(),2)+mpz_sizeinbase(q.d.get_mpz_t(),2)+7)/8;};charge(v.A);charge(v.T);for(auto&q:v.copy)charge(q);for(auto&q:v.sem)charge(q);}
  }return checked(z);
 }
 std::vector<Result<P>> run(const RawCase&X,const std::vector<bool>&keep){
  for(U t=0;t<X.prompt.size();t++){auto i=X.pre.find(t);advance(uint8_t(X.prompt[t]),i==X.pre.end()?nullptr:&i->second);}
  std::array<P,2>Z{V[0].T,V[1].T};std::vector<Result<P>>out(C.word.size());auto mask=C.mask(keep);
  auto dfs=[&](auto&&self,U j)->void{
   if(C.N[j].term>=0&&keep[C.N[j].term]){
    auto&r=out[C.N[j].term];for(U k=0;k<2;k++){r.cyl[k]=N::ratio_v(V[k].T,Z[k]);r.complete[k]=N::ratio_v(V[k].A,Z[k]);}
   }
   auto i=X.branch.find(j);auto*o=i==X.branch.end()?nullptr:&i->second;
   for(auto x:C.N[j].child)if(mask[x.second]){
    Undo u(S,x.first);U p=u.payload()+state_payload();journal+=p;journal_peak=std::max(journal_peak,journal);
    auto save=V;advance(x.first,o);posterior_named_peak=std::max(posterior_named_peak,state_payload());
    self(self,x.second);u.restore();V=std::move(save);journal-=p;
   }
  };dfs(dfs,0);
  if(S.t!=X.prompt.size()||journal)throw std::runtime_error("prompt rollback");
  return out;
 }
};
static W exact_named_upper(const Param&B,const Candidates&C,const RawCase&X,U H){
 W mx=0;auto rows=[&](const std::map<U,Offer>&M){for(auto&kv:M){W z=0;for(auto&q:kv.second.q)z+=mpz_sizeinbase(q.d.get_mpz_t(),2);mx=std::max(mx,z);}};
 rows(X.pre);rows(X.branch);
 W per=W(B.D+2)*bbits(checked(W(H)+256))+bbits(B.T)+bbits(intervals(H,B.K))+128+mx;
 W bits=W(H+1)*per+2, q=sizeof(Q)+2*((bits+7)/8);
 // two states, branch stack/current/temporary positive values, leaf ratios
 // (ratio numerators/denominators may double the absolute prefix bit bound).
 W fields=2*W(std::min(H,B.K)+1)+C.suffix.size()+5;
 return W(C.depth+4)*fields*q+4*W(C.word.size())*(sizeof(Q)+4*((bits+7)/8));
}
static std::vector<U>possible(const std::vector<Result<R>>&v,U k){
 S lo{};for(auto&p:v)if(cmpS(p.cyl[k].lo,lo)>0)lo=p.cyl[k].lo;std::vector<U>z;
 for(U j=0;j<v.size();j++)if(cmpS(v[j].cyl[k].hi,lo)>=0)z.push_back(j);return z;
}
static std::vector<U>best_exact(const std::vector<Result<Q>>&v,U k,const std::vector<U>&K){
 std::vector<U>z;for(U j:K){if(z.empty()||cmpQ(v[j].cyl[k],v[z[0]].cyl[k])>0)z={j};else if(!cmpQ(v[j].cyl[k],v[z[0]].cyl[k]))z.push_back(j);}return z;
}
static void ints(const std::vector<U>&v){std::cout<<"[";for(U j=0;j<v.size();j++){if(j)std::cout<<",";std::cout<<v[j];}std::cout<<"]";}
static void printQ(const Q&q){std::cout<<"[\""<<q.n.get_str()<<"\",\""<<q.d.get_str()<<"\"]";}
int main(int argc,char**argv){
 try{
  if(argc!=6&&argc!=7)throw std::invalid_argument("packet named_budget exact_mode exact_raw_step_cap seconds [0auto|1shared|2direct]");
  auto begin=Clock::now();auto w=read(argv[1]);PacketRead D(w);Param B=Param::parse(D.field());U a=D.u(),b=D.u();if(!a||!b)throw std::invalid_argument("semantic gate");checked(W(a)+b);
  U n=D.u();if(!n||n>w.size())throw std::invalid_argument("candidate count");std::vector<std::string>W0;for(U j=0;j<n;j++)W0.push_back(D.field());Candidates C(std::move(W0));
  U m=D.u(),budget=std::stoull(argv[2]),mode=std::stoull(argv[3]),cap=std::stoull(argv[4]);double secs=std::stod(argv[5]);int policy=argc==7?std::stoi(argv[6]):0;if(mode>2||policy<0||policy>2||!budget||secs<=0||m>w.size())throw std::invalid_argument("resource contract");
  U total_steps=0,total_exact=0,resolved=0,shared=0;
  for(U i=0;i<m;i++){
   auto t0=Clock::now();RawCase X=read_case(D,C);U H=checked(W(X.prompt.size())+C.depth);Layout l=layout(B,C,X.prompt.size(),budget,policy);
   std::vector<bool>all(n,true);auto P=std::make_unique<Pair<R>>(B,C,a,b,H,l,secs,begin);auto v=P->run(X,all);total_steps+=P->bytes;shared+=l.shared;
   U source_peak=P->S.peak_payload,source_scratch=P->S.peak_scratch,journal_peak=P->journal_peak,post_peak=P->posterior_named_peak,steps=P->bytes,active=P->active;
   U scan_queries=P->S.scan_queries,scan_bytes=P->S.scan_bytes,index_queries=P->S.index_queries,source_updates=P->S.updates,ppm_used=P->S.used(),ppm_drop=P->S.dropped();
   P.reset(); // exact replay does not coexist with the full interval source/index
   auto k0=possible(v,0),k1=possible(v,1);bool ex=false;std::vector<bool>keep(n,mode==2);if(mode==1&&(k0.size()>1||k1.size()>1)){for(U j:k0)keep[j]=true;for(U j:k1)keep[j]=true;}
   std::vector<Result<Q>>q;U est=X.prompt.size();auto mask=C.mask(keep);for(U j=1;j<mask.size();j++)est+=mask[j];
   U qops=0,qn=0;W eq=exact_named_upper(B,C,X,H);std::optional<Layout> exlayout;
   if(eq<budget){try{exlayout=layout(B,C,X.prompt.size(),budget-U(eq),policy);}catch(const std::length_error&){}}
   bool exact_admitted=bool(exlayout);
   if(mode&&mask[0]&&est<=cap-total_exact&&exact_admitted){
    Pair<Q>E(B,C,a,b,H,*exlayout,secs,begin);q=E.run(X,keep);total_exact+=E.bytes;qops=E.bytes;qn=E.posterior_named_peak;
    for(U j=0;j<n;j++)if(keep[j])for(U k=0;k<2;k++)if(!encloses(v[j].cyl[k],q[j].cyl[k])||!encloses(v[j].complete[k],q[j].complete[k]))throw std::runtime_error("exact cylinder enclosure");
    k0=best_exact(q,0,k0);k1=best_exact(q,1,k1);ex=true;
   }
   bool done=ex||(k0.size()==1&&k1.size()==1);resolved+=done;
   std::cout<<"{\"case\":"<<i<<",\"prompt_bytes\":"<<X.prompt.size()<<",\"candidate_count\":"<<n<<",\"prefix_free\":"<<(C.prefix_free?"true":"false")<<",\"shared\":"<<(l.shared?"true":"false")<<",\"named_layout_upper\":"<<l.upper<<",\"direct_scan_record_proxy_bound\":"<<checked(l.scan_proxy)<<",\"shared_required_ancestor_updates\":"<<checked(l.update_proxy)<<",\"scan_queries\":"<<scan_queries<<",\"scan_prefix_bytes_proxy\":"<<scan_bytes<<",\"index_queries\":"<<index_queries<<",\"source_updates\":"<<source_updates<<",\"prompt_ppm_used\":"<<ppm_used<<",\"prompt_ppm_dropped\":"<<ppm_drop<<",\"source_peak\":"<<source_peak<<",\"source_scratch\":"<<source_scratch<<",\"journal_peak\":"<<journal_peak<<",\"posterior_named_peak\":"<<post_peak<<",\"exact_posterior_named_peak\":"<<qn<<",\"exact_shared\":"<<(ex&&exlayout->shared?"true":"false")<<",\"exact_named_admitted\":"<<(exact_admitted?"true":"false")<<",\"steps\":"<<steps<<",\"exact_steps\":"<<qops<<",\"semantic_active_steps\":"<<active<<",\"exact\":"<<(ex?"true":"false")<<",\"resolved\":"<<(done?"true":"false")<<",\"base_best\":";ints(k0);std::cout<<",\"semantic_best\":";ints(k1);std::cout<<",\"scores\":[";
   for(U j=0;j<n;j++){if(j)std::cout<<",";std::cout<<"{\"base\":";printR(v[j].cyl[0]);std::cout<<",\"semantic\":";printR(v[j].cyl[1]);std::cout<<",\"base_complete\":";printR(v[j].complete[0]);std::cout<<",\"semantic_complete\":";printR(v[j].complete[1]);
    if(mode==2&&ex){std::cout<<",\"exact_base\":";printQ(q[j].cyl[0]);std::cout<<",\"exact_semantic\":";printQ(q[j].cyl[1]);std::cout<<",\"exact_base_complete\":";printQ(q[j].complete[0]);std::cout<<",\"exact_semantic_complete\":";printQ(q[j].complete[1]);}std::cout<<"}";}
   std::cout<<"],\"seconds\":"<<elapsed(t0)<<"}"<<std::endl;
  }
  if(D.p!=w.size())throw std::runtime_error("packet trailing");
  std::cout<<"{\"cases\":"<<m<<",\"resolved\":"<<resolved<<",\"shared\":"<<shared<<",\"source_steps\":"<<total_steps<<",\"exact_steps\":"<<total_exact<<",\"candidate_trie_nodes\":"<<C.N.size()<<",\"suffix_states\":"<<C.suffix.size()<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<",\"packet_bytes\":"<<w.size()<<"}"<<std::endl;return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

