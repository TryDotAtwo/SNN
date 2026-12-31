// NCL1/NCL2 online predictive observer, no raw history retained.
// Positive relative-to-base interval lane and independent exact common
// integer gauge lane (arbitrary limb cap, exact MAP and sampling).
#include "frozen_context_native.cpp"
namespace ncl_online {
using frozen_context::Model;using frozen_context::SessionStats;
using Rat=mpq_class;
static constexpr UI NIL=UINT32_MAX;
struct Word{U offset,length,odds;};
struct Node{std::vector<std::pair<unsigned,UI>> child;W terminal=0;UI depth=0;};
struct Stats{
 U route=0,bytes=0,state=0,leaf=0,nodes=0,words=0,duration=0,pending=0,shadow=0,cache_route=0,cache_cells=0,cache_hits=0,cache_misses=0,potential_edges=0,queries=0,greedy=0,unresolved=0,samples=0,exact_bits=0,named=0,base_named=0;
 double prepare=0,query_seconds=0,update_seconds=0,map_seconds=0,sample_seconds=0;
};
static S quo(S a,S b,bool up){
 if(!b.m)throw std::domain_error("NCL positive divisor");if(!a.m)return {};
 W z=W(a.m)<<64,q=z/b.m;if(up&&z%b.m)++q;
 return ks(norm(q,a.e-b.e-64,up));
}
static R divR(R a,R b){return kr({quo(a.lo,b.hi,false),quo(a.hi,b.lo,true)});}
static void shiftR(R &x,I e){for(S*p:{&x.lo,&x.hi})if(p->m){__int128 z=__int128(p->e)-e;if(z<-KAT_EXP||z>KAT_EXP)throw std::length_error("NCL gauge exponent");p->e=I(z);}}
static U bits(const Big&x){return x==0?0:mpz_sizeinbase(x.get_mpz_t(),2);}
static Big big(W x){return Model::bigword(x);}
static S bigendpoint(const Big&x,bool up){
 if(x<0)throw std::domain_error("NCL nonnegative integer");if(x==0)return {};
 U b=bits(x);if(b<=64)return norm(W(x.get_ui()),0,up);
 U s=b-64;if(s>U(KAT_EXP)-128)throw std::length_error("NCL integer exponent");
 Big q=x>>s;W m=q.get_ui();if(up&&mpz_scan1(x.get_mpz_t(),0)<s)++m;
 return ks(norm(m,I(s),up));
}
static R bigR(const Big&x){return kr({bigendpoint(x,false),bigendpoint(x,true)});}
static R rationalR(const Rat&q){return frozen_context::proper(divR(bigR(q.get_num()),bigR(q.get_den())));}
struct Tree{
 std::vector<Node>T;std::vector<W>A;W total=0;U D=0,maxword=0,words=0;
 Tree(const U*t,U d,U den,const uint8_t*bank,U nb,const Word*w,U nw,bool v2,U memory):D(d),words(nw){
  if(!d||d>=NIL||!den||!t||t[0]||nb&&!bank||nw&&!w||nb>=NIL)throw std::invalid_argument("NCL topology");
  W bound=(W(nb)+1)*(sizeof(Node)+4*sizeof(std::pair<unsigned,UI>))+W(d+1)*sizeof(W);
  if(bound>memory||bound>SIZE_MAX)throw std::length_error("NCL trie cap");
  W sum=0;for(U l=1;l<=D;l++)sum+=t[l];if(!sum||sum>UINT64_MAX)throw std::invalid_argument("NCL duration total");
  total=sum*den;A.resize(D+1);for(U l=1;l<=D;l++)A[l]=W(t[l])*den;T.reserve(nb+1);T.emplace_back();
  for(U j=0;j<nw;j++){
   auto x=w[j];if(!x.length||x.length>D||!x.odds||!v2&&!t[x.length]||x.offset>nb||x.length>nb-x.offset)throw std::invalid_argument("NCL operation");
   UI q=0;for(U i=0;i<x.length;i++){
    unsigned c=bank[x.offset+i];auto k=std::find_if(T[q].child.begin(),T[q].child.end(),[&](auto a){return a.first==c;});
    if(k!=T[q].child.end())q=k->second;else{UI z=T.size(),depth=T[q].depth+1;T[q].child.emplace_back(c,z);T.emplace_back();T.back().depth=depth;q=z;}
   }
   if(T[q].terminal)throw std::invalid_argument("NCL duplicate word");
   T[q].terminal=W(v2?sum:W(t[x.length]))*x.odds;maxword=std::max(maxword,x.length);
  }
  for(auto&x:T)std::sort(x.child.begin(),x.child.end());
  if(named()>memory)throw std::length_error("NCL actual trie cap");
 }
 UI child(UI q,unsigned c)const{auto&x=T[q].child;auto j=std::lower_bound(x.begin(),x.end(),std::make_pair(c,UI(0)));return j!=x.end()&&j->first==c?j->second:NIL;}
 W named()const{W z=W(T.capacity())*sizeof(Node)+W(A.capacity())*sizeof(W);for(auto&x:T)z+=W(x.child.capacity())*sizeof(std::pair<unsigned,UI>);return z;}
};
struct Base{
 Model&m;Tree K;U memory,bitcap;UI state=0;SessionStats ss{};Stats st{};std::mt19937_64 rng;
 Clock::time_point start;double budget;
 Base(Model&base,const U*t,U d,U den,const uint8_t*bank,U nb,const Word*w,U nw,bool v2,U cap,U bits,U seed,double sec):
  m(base),K(t,d,den,bank,nb,w,nw,v2,cap>base.named()?cap-base.named():0),memory(cap),bitcap(bits),rng(seed),start(Clock::now()),budget(sec){
  if(cap>m.mem||m.named()+K.named()>cap||!bits)throw std::length_error("NCL combined payload");st.nodes=K.T.size();st.words=nw;st.duration=d;st.base_named=m.named();
 }
 virtual ~Base()=default;
 void begin(double sec){start=Clock::now();budget=sec;check();}
 void check(){frozen_context::timecheck(start,budget);}
 R bp(UI s,unsigned c){return m.probability(m.N[s].emit,c,ss);}
 UI next(UI s,unsigned c){return m.step(s,c,ss);}
 virtual W named()const=0;
 U basecap()const{W z=named();if(z>=memory)throw std::length_error("NCL resident cap");return U(W(memory)-z);}
 virtual R probability(unsigned)=0;
 virtual int map()=0;
 virtual unsigned sample()=0;
 virtual R observe(unsigned)=0;
 virtual void reset()=0;
 virtual Rat exact_probability(unsigned){throw std::invalid_argument("NCL exact observer required");}
 virtual void weights(R*out){if(m.named()+named()+256*sizeof(R)>memory)throw std::length_error("NCL full-law output cap");for(unsigned c=0;c<256;c++){out[c]=probability(c);if((c&31)==0)check();}}
 virtual Stats stats(){st.state=state;st.leaf=m.N[state].emit;st.named=checked(named());st.base_named=m.named();return st;}
 void baseobserve(unsigned c){state=next(state,c);++st.bytes;}
 int basemap(){int q=m.map(m.N[state].emit,bitcap,std::max(0.,budget-elapsed(start)),basecap(),ss);return q;}
};
struct RPending{UI q;R unit;};
struct RFrame{UI q,s;U child;R sum,from;};
struct Memo{U key=UINT64_MAX;R value{};};
struct Interval:Base{
 R A=one(),launch{},common{},total{};std::vector<R>S0,S1,dense;
 std::vector<RPending>P0,P1;std::vector<RFrame>stack;std::vector<Memo>memo;
 std::array<R,256>corr{};std::array<bool,256>used{};bool ready=false;
 Interval(Model&m,const U*t,U d,U den,const uint8_t*bank,U nb,const Word*w,U nw,bool v2,U cap,U bits,U seed,double seconds,U horizon,U cachelimit):
  Base(m,t,d,den,bank,nb,w,nw,v2,cap,bits,seed,seconds){
  st.route=0;W z=W(d+1)*2*sizeof(R)+W(K.maxword)*2*sizeof(RPending)+W(K.maxword+1)*sizeof(RFrame)+sizeof(Interval);
  if(m.named()+K.named()+z>memory||z>SIZE_MAX)throw std::length_error("NCL interval state cap");
  S0.resize(d+1);S1.resize(d+1);P0.reserve(K.maxword);P1.reserve(K.maxword);stack.reserve(K.maxword+1);
  if(m.named()+named()>memory)throw std::length_error("NCL actual interval state cap");W remaining=W(memory)-m.named()-named();W cells=W(m.N.size())*K.T.size();
  // Caller-declared consumption horizon governs cache admission;
  // no horizon means one state's worth of potential visits as a
  // small bounded cache, with exact uncached recurrence fallback.
  W visits=horizon?W(horizon)*(K.T.size()+1):W(m.N.size());
  W budget0=std::min<W>(remaining,cachelimit?W(cachelimit):remaining);
  if(nw&&cells<=visits&&cells*sizeof(R)<=budget0&&cells<=SIZE_MAX/sizeof(R)){
   dense.resize(size_t(cells));st.cache_route=1;st.cache_cells=dense.size();
  }else if(nw){
   W q=std::min<W>({cells,visits,budget0/sizeof(Memo),W(SIZE_MAX/sizeof(Memo))});
   if(q){memo.resize(size_t(q));st.cache_route=2;st.cache_cells=memo.size();}
  }
  if(m.named()+named()>memory)throw std::length_error("NCL actual interval cache cap");st.prepare=elapsed(start);reset();
 }
 W named()const override{return sizeof(Interval)+K.named()+W(S0.capacity()+S1.capacity()+dense.capacity())*sizeof(R)+W(P0.capacity()+P1.capacity())*sizeof(RPending)+W(stack.capacity())*sizeof(RFrame)+W(memo.capacity())*sizeof(Memo);}
 U key(UI q,UI s)const{return checked(W(q)*m.N.size()+s);}
 bool get(UI q,UI s,R&out){
  U k=key(q,s);if(!dense.empty()){out=dense[k];if(out.lo.m){++st.cache_hits;return true;}}
  else if(!memo.empty()){auto&a=memo[frozen_context::hash(k)%memo.size()];if(a.key==k){out=a.value;++st.cache_hits;return true;}}
  ++st.cache_misses;return false;
 }
 void set(UI q,UI s,R v){U k=key(q,s);if(!dense.empty())dense[k]=v;else if(!memo.empty())memo[frozen_context::hash(k)%memo.size()]={k,v};}
 R potential(UI q,UI s){
  R v;if(get(q,s,v))return v;
  stack.clear();stack.push_back({q,s,0,ki(K.T[q].terminal),one()});
  while(!stack.empty()){
   auto&f=stack.back();auto&x=K.T[f.q];
   if(f.child==x.child.size()){
    R z=f.sum,from=f.from;set(f.q,f.s,z);stack.pop_back();if(stack.empty())return z;
    stack.back().sum=kp(stack.back().sum,kt(from,z));continue;
   }
   auto[c,k]=x.child[f.child++];if((++st.potential_edges&1023)==0)check();R p=bp(f.s,c);UI ns=next(f.s,c);R z;
   if(get(k,ns,z))f.sum=kp(f.sum,kt(p,z));
   else stack.push_back({k,ns,0,ki(K.T[k].terminal),p});
  }throw std::logic_error("NCL potential");
 }
 void query(){
  if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);corr.fill({});total={};launch={};common={};
  if(!K.words){common=total=one();ready=true;st.query_seconds+=elapsed(t);return;}
  if(A.hi.m){R Z=kp(ki(K.total),potential(0,state));launch=divR(A,Z);}
  common=km(launch,K.total);for(U r=1;r<=K.D;r++)common=kp(common,S0[r]);
  auto add=[&](UI q,R u){if(!u.hi.m)return;for(auto[c,k]:K.T[q].child){R z=kt(u,potential(k,next(state,c)));corr[c]=kp(corr[c],z);used[c]=true;}};
  add(0,launch);for(auto&p:P0)add(p.q,p.unit);
  total=common;for(unsigned c=0;c<256;c++)if(used[c])total=kp(total,kt(bp(state,c),corr[c]));
  if(!common.lo.m||!total.lo.m)throw std::logic_error("NCL shadow reserve");ready=true;st.query_seconds+=elapsed(t);check();
 }
 R probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");if(!K.words)return bp(state,c);query();return frozen_context::proper(divR(kt(bp(state,c),kp(common,corr[c])),total));}
 int map()override{
  auto t=Clock::now();++st.greedy;int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}if(!K.words){st.map_seconds+=elapsed(t);return q;}query();
  if(m.named()+named()+256*sizeof(R)>memory){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}std::array<R,256>x{};used[q]=true;int best=-1;
  for(unsigned c=0;c<256;c++)if(used[c]){x[c]=kt(bp(state,c),kp(common,corr[c]));if(best<0||cmpS(x[c].lo,x[best].lo)>0)best=c;}
  for(unsigned c=0;c<256;c++)if(used[c]&&int(c)!=best){int v=cmpS(x[best].lo,x[c].hi);if(v<0||v==0&&best>int(c)){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}}
  st.map_seconds+=elapsed(t);return best;
 }
 unsigned sample()override{if(!K.words){auto t=Clock::now();++st.samples;unsigned c=m.sample(m.N[state].emit,rng);st.sample_seconds+=elapsed(t);return c;}throw std::invalid_argument("exact sampling requires exact observer route");}
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c);
  if(!K.words){baseobserve(c);ready=false;st.update_seconds+=elapsed(t);return p;}
  R a=kp(S0[1],km(launch,K.A[1]));std::fill(S1.begin(),S1.end(),R{});P1.clear();
  for(U r=1;r<K.D;r++)S1[r]=kp(S0[r+1],km(launch,K.A[r+1]));
  auto use=[&](UI q,R u){if(!u.hi.m)return;UI k=K.child(q,c);if(k==NIL)return;auto&x=K.T[k];a=kp(a,km(u,x.terminal));if(!x.child.empty())P1.push_back({k,u});};
  use(0,launch);for(auto&x:P0)use(x.q,x.unit);
  R nexttotal=kp(common,corr[c]);if(!nexttotal.lo.m)throw std::logic_error("NCL positive observation");
  I shift=nexttotal.hi.e+63;shiftR(a,shift);for(auto&v:S1)shiftR(v,shift);for(auto&v:P1)shiftR(v.unit,shift);
  check();UI ns=next(state,c);A=a;S0.swap(S1);P0.swap(P1);state=ns;++st.bytes;ready=false;st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{state=0;A=one();std::fill(S0.begin(),S0.end(),R{});P0.clear();ready=false;}
 Stats stats()override{st.pending=P0.size();st.shadow=0;for(auto x:S0)st.shadow+=x.hi.m!=0;return Base::stats();}
};
struct BPending{UI q;Big unit;};
struct QFrame{UI q,s;U child;Rat sum,from;};
struct Exact:Base{
 Big A=1;std::vector<Big>S0,S1;std::vector<BPending>P0,P1;std::vector<QFrame>stack;
 Rat launch=0,common=0,total=1,Z=1;std::array<Rat,256>corr;std::array<bool,256>used{};bool ready=false;W limb_reserve=0;
 Exact(Model&m,const U*t,U d,U den,const uint8_t*bank,U nb,const Word*w,U nw,bool v2,U cap,U bits,U seed,double sec):
  Base(m,t,d,den,bank,nb,w,nw,v2,cap,bits,seed,sec){
  st.route=1;if(bitsW(K.total)>bitcap)throw std::length_error("NCL exact coefficient bits");for(auto x:K.A)if(bitsW(x)>bitcap)throw std::length_error("NCL exact shadow bits");for(auto&x:K.T)if(bitsW(x.terminal)>bitcap)throw std::length_error("NCL exact boost bits");
  // Named worst-size exact integer/rational lane/stack reserve.
  // Inputs/results <= bitcap; GMP temporary products up to 2*cap+1
  // and allocator bookkeeping are distinct from physical RSS.
  W objects=W(d+1)*2+W(K.maxword)*2+W(K.maxword+1)*4+W(256)*4+64;
  W limb=(W(bitcap)+7)/8;if(objects>~W(0)/(limb*4+16))throw std::length_error("NCL exact payload width");limb_reserve=objects*(limb*4+16);
  W z=W(d+1)*2*sizeof(Big)+W(K.maxword)*2*sizeof(BPending)+W(K.maxword+1)*sizeof(QFrame)+sizeof(Exact)+limb_reserve;
  if(z>memory||m.named()+K.named()+z>memory||z>SIZE_MAX)throw std::length_error("NCL exact reserve");
  S0.resize(d+1);S1.resize(d+1);P0.reserve(K.maxword);P1.reserve(K.maxword);stack.reserve(K.maxword+1);
  st.prepare=elapsed(start);reset();
 }
 W named()const override{return sizeof(Exact)+K.named()+W(S0.capacity()+S1.capacity())*sizeof(Big)+W(P0.capacity()+P1.capacity())*sizeof(BPending)+W(stack.capacity())*sizeof(QFrame)+limb_reserve;}
 void guard(const Big&x){U b=bits(x);if(x<0||b>bitcap)throw std::length_error("NCL exact state bit cap");st.exact_bits=std::max(st.exact_bits,b);}
 Rat good(Rat q){guard(q.get_num());guard(q.get_den());if(q<=0&&q!=0)throw std::logic_error("NCL negative mass");return q;}
 Big goodB(Big q){guard(q);return q;}
 Rat add(const Rat&a,const Rat&b){return good(a+b);}
 Rat mul(const Rat&a,const Rat&b){return good(a*b);}
 Rat div(const Rat&a,const Rat&b){if(b<=0)throw std::logic_error("NCL exact divisor");return good(a/b);}
 Rat bpq(UI s,unsigned c){
  UI r=m.N[s].emit;Big n,d;
  if(m.F[r].D){n=big(m.numerator(r,c));d=big(m.F[r].D);}
  else {n=m.big_numerator(r,c,bitcap,start,budget);d=256;for(UI x=r;x;x=m.F[x].parent){d*=big(m.F[x].den);guard(d);}}
  Rat q(n,d);q.canonicalize();return good(q);
 }
 Rat potential(UI q,UI s){
  stack.clear();stack.push_back({q,s,0,Rat(big(K.T[q].terminal)),Rat(1)});
  while(!stack.empty()){
   auto&f=stack.back();auto&x=K.T[f.q];
   if(f.child==x.child.size()){
    Rat z=f.sum,from=f.from;stack.pop_back();if(stack.empty())return good(z);
    stack.back().sum=add(stack.back().sum,mul(from,z));continue;
   }
   auto[c,k]=x.child[f.child++];if((++st.potential_edges&255)==0)check();Rat p=bpq(f.s,c);UI ns=next(f.s,c);
   stack.push_back({k,ns,0,Rat(big(K.T[k].terminal)),std::move(p)});
  }throw std::logic_error("NCL exact potential");
 }
 void query(){
  if(ready)return;auto t=Clock::now();++st.queries;used.fill(false);for(auto&x:corr)x=0;
  if(!K.words){common=total=1;ready=true;return;}
  launch=0;Z=1;if(A!=0){Z=add(Rat(big(K.total)),potential(0,state));launch=div(Rat(A),Z);}
  common=mul(launch,Rat(big(K.total)));for(U r=1;r<=K.D;r++)common=add(common,Rat(S0[r]));
  auto addterms=[&](UI q,const Rat&u){if(u==0)return;for(auto[c,k]:K.T[q].child){corr[c]=add(corr[c],mul(u,potential(k,next(state,c))));used[c]=true;}};
  addterms(0,launch);for(auto&p:P0)addterms(p.q,Rat(p.unit));
  total=common;for(unsigned c=0;c<256;c++)if(used[c])total=add(total,mul(bpq(state,c),corr[c]));
  if(common<=0||total<=0)throw std::logic_error("NCL exact shadow reserve");ready=true;st.query_seconds+=elapsed(t);check();
 }
 Rat exact_probability(unsigned c)override{if(c>=256)throw std::invalid_argument("byte");if(!K.words)return bpq(state,c);query();return div(mul(bpq(state,c),add(common,corr[c])),total);}
 R probability(unsigned c)override{return rationalR(exact_probability(c));}
 int map()override{
  auto t=Clock::now();++st.greedy;int q=basemap();if(q<0){++st.unresolved;st.map_seconds+=elapsed(t);return -1;}if(!K.words){st.map_seconds+=elapsed(t);return q;}
  query();used[q]=true;int best=-1;Rat a=0;
  for(unsigned c=0;c<256;c++)if(used[c]){Rat z=mul(bpq(state,c),add(common,corr[c]));if(best<0||z>a){a=z;best=c;}}
  st.map_seconds+=elapsed(t);return best;
 }
 Big draw(const Big&n){if(n<=0)throw std::logic_error("NCL random range");Big m=n-1;U b=bits(m);if(!b)return 0;for(;;){check();Big z=0;for(U k=0;k<b;k+=64){z<<=64;z+=rng();}mpz_fdiv_r_2exp(z.get_mpz_t(),z.get_mpz_t(),b);if(z<n)return z;}}
 unsigned sample()override{
  auto t=Clock::now();++st.samples;if(!K.words){unsigned c=m.sample(m.N[state].emit,rng);st.sample_seconds+=elapsed(t);return c;}query();
  std::vector<std::pair<unsigned,Rat>>M;M.reserve(257);M.push_back({256,common});Big den=common.get_den();
  for(unsigned c=0;c<256;c++)if(corr[c]>0){Rat v=mul(bpq(state,c),corr[c]);Big d;mpz_lcm(d.get_mpz_t(),den.get_mpz_t(),v.get_den_mpz_t());guard(d);den=std::move(d);M.push_back({c,std::move(v)});}
  std::vector<Big>w;w.reserve(M.size());Big z=0;
  for(auto&m:M){Big x=goodB(m.second.get_num()*(den/m.second.get_den()));w.push_back(x);z=goodB(z+x);}
  Big r=draw(z);for(U j=0;j<w.size();j++){if(r<w[j]){st.sample_seconds+=elapsed(t);return M[j].first==256?m.sample(m.N[state].emit,rng):M[j].first;}r-=w[j];}
  throw std::logic_error("NCL sampling mass");
 }
 R observe(unsigned c)override{
  if(c>=256)throw std::invalid_argument("byte");auto t=Clock::now();R p=probability(c);
  if(!K.words){baseobserve(c);ready=false;st.update_seconds+=elapsed(t);return p;}
  Big z=Z.get_num(),u=goodB(A*Z.get_den());Big a=goodB(goodB(S0[1]*z)+goodB(u*big(K.A[1])));
  for(auto&x:S1)x=0;P1.clear();for(U r=1;r<K.D;r++)S1[r]=goodB(goodB(S0[r+1]*z)+goodB(u*big(K.A[r+1])));
  auto use=[&](UI q,const Big&v){if(v==0)return;UI k=K.child(q,c);if(k==NIL)return;auto&x=K.T[k];a=goodB(a+goodB(v*big(x.terminal)));if(!x.child.empty())P1.push_back({k,v});};
  use(0,u);for(auto&x:P0)use(x.q,goodB(x.unit*z));
  Big g=a;for(auto&x:S1)g=bgcd(g,x);for(auto&x:P1)g=bgcd(g,x.unit);if(g<=0)throw std::logic_error("NCL exact gauge");
  a/=g;for(auto&x:S1)x/=g;for(auto&x:P1)x.unit/=g;
  check();UI ns=next(state,c);A=std::move(a);S0.swap(S1);P0.swap(P1);state=ns;++st.bytes;ready=false;st.update_seconds+=elapsed(t);return p;
 }
 void reset()override{state=0;A=1;for(auto&x:S0)x=0;P0.clear();ready=false;}
 Stats stats()override{st.pending=P0.size();st.shadow=0;for(auto&x:S0)st.shadow+=x!=0;return Base::stats();}
};
extern "C" void* ncl_online_new(void*m,const U*t,U d,U den,const void*bank,U nb,const Word*w,U nw,int v2,U memory,U bits,U seed,double seconds,U horizon,U cache,int route,Stats*out,int*rc)noexcept{
 try{if(!m||!out||!rc||route<0||route>1)return nullptr;*rc=2;auto start=Clock::now();auto&b=*static_cast<Model*>(m);std::unique_ptr<Base>p;
  W packet=(W(d)+1)*sizeof(U)+nb+W(nw)*sizeof(Word);if(packet>=memory)throw std::length_error("NCL external prepare packet");U cap=U(W(memory)-packet);
  if(route)p=std::make_unique<Exact>(b,t,d,den,static_cast<const uint8_t*>(bank),nb,w,nw,v2!=0,cap,bits,seed,seconds);
  else p=std::make_unique<Interval>(b,t,d,den,static_cast<const uint8_t*>(bank),nb,w,nw,v2!=0,cap,bits,seed,seconds,horizon,cache);
  frozen_context::timecheck(start,seconds);p->memory=memory;p->st.prepare=elapsed(start);*out=p->stats();*rc=0;return p.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void ncl_online_free(void*p)noexcept{delete static_cast<Base*>(p);}
extern "C" int ncl_online_reset(void*p)noexcept{try{static_cast<Base*>(p)->reset();return 0;}catch(...){return 2;}}
extern "C" int ncl_online_probability(void*p,unsigned c,double seconds,R*out)noexcept{try{auto&x=*static_cast<Base*>(p);x.begin(seconds);*out=x.probability(c);return 0;}catch(...){return 2;}}
extern "C" int ncl_online_weights(void*p,double seconds,R*out)noexcept{try{auto&x=*static_cast<Base*>(p);x.begin(seconds);x.weights(out);return 0;}catch(...){return 2;}}
extern "C" int ncl_online_map(void*p,double seconds,int*out)noexcept{try{auto&x=*static_cast<Base*>(p);x.begin(seconds);*out=x.map();return 0;}catch(...){return 2;}}
extern "C" int ncl_online_sample(void*p,double seconds,unsigned*out)noexcept{try{auto&x=*static_cast<Base*>(p);x.begin(seconds);*out=x.sample();return 0;}catch(...){return 2;}}
extern "C" int ncl_online_observe(void*p,unsigned c,double seconds,R*out)noexcept{try{auto&x=*static_cast<Base*>(p);x.begin(seconds);*out=x.observe(c);return 0;}catch(...){return 2;}}
extern "C" int ncl_online_stats(void*p,Stats*out)noexcept{try{*out=static_cast<Base*>(p)->stats();return 0;}catch(...){return 2;}}
extern "C" int ncl_online_exact(void*p,unsigned c,double seconds,void*n,U ncap,U*ns,void*d,U dcap,U*ds)noexcept{
 try{auto&x=*static_cast<Base*>(p);x.begin(seconds);Rat q=x.exact_probability(c);Big a=q.get_num(),b=q.get_den();*ns=(bits(a)+7)/8;*ds=(bits(b)+7)/8;
  if(!n&&!d)return 0;if(!n||!d||ncap<*ns||dcap<*ds)return 3;if(x.m.named()+x.named()+*ns+*ds>x.memory)return 2;size_t z=0;mpz_export(n,&z,1,1,1,0,a.get_mpz_t());if(z!=*ns)return 2;mpz_export(d,&z,1,1,1,0,b.get_mpz_t());return z==*ds?0:2;
 }catch(...){return 2;}
}
} // namespace ncl_online

