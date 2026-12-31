// Native packed NCM1 exact context+phase0 COPY gate consumer.
// Reuses root interval arithmetic and exact source count trie.
#define CIC_ONLINE_NO_MAIN
#include "causal_interval_online.cpp"
#undef CIC_ONLINE_NO_MAIN
#include <unordered_set>
#include <memory>
#include <set>
struct NRead{
 const std::string&w;size_t p=0;
 U var(){
  U x=0;unsigned k=0;size_t q=p;
  for(;;){if(p>=w.size()||k>=64)throw std::runtime_error("NCM1 ULEB");unsigned b=uint8_t(w[p++]);if(k==63&&(b&127)>1)throw std::overflow_error("NCM1 ULEB");x|=U(b&127)<<k;
   if(b<128){if(p>q+1&&!b)throw std::runtime_error("noncanonical ULEB");return x;}k+=7;}
 }
 unsigned byte(){if(p>=w.size())throw std::runtime_error("NCM1 byte");return uint8_t(w[p++]);}
 size_t take(U n){if(n>w.size()-p)throw std::runtime_error("NCM1 truncated");size_t q=p;p+=n;return q;}
 UI count(){U z=var();if(!z||z>UINT32_MAX)throw std::length_error("native state/row width");return UI(z);}
 UI idx(){U z=var();if(z>UINT32_MAX)throw std::length_error("native index width");return UI(z);}
};
struct NCCol{
 UI m,n;unsigned b;size_t off,bytes;
 NCCol(NRead&r,UI m,UI n):m(m),n(n),b(bbits(U(n-1))){
  bytes=size_t((W(m)*b+7)/8);off=r.take(bytes);
  if(bytes&&W(m)*b%8&&uint8_t(r.w[off+bytes-1])>>(unsigned(W(m)*b%8)))throw std::runtime_error("NCM1 bit padding");
  for(UI i=0;i<m;i++)if(get(r.w,i)>=n)throw std::runtime_error("NCM1 column alphabet");
 }
 UI get(const std::string&w,UI i)const{
  if(i>=m)throw std::out_of_range("NCM1 col");if(!b)return 0;
  U q=U(i)*b;size_t j=q/8;unsigned k=q%8,sz=(b+k+7)/8;U z=0;
  // Width<=32, at most five bytes, bounded by own column.
  if(j+sz>bytes)throw std::runtime_error("NCM1 col read");for(unsigned a=0;a<sz;a++)z|=U(uint8_t(w[off+j+a]))<<(a*8);
  return UI((z>>k)&((U(1)<<b)-1));
 }
};
struct NCMap{
 UI m,n,def=0;bool sparse=false;std::unique_ptr<NCCol>dense;std::vector<UI>pos,ref;
 NCMap(NRead&r,UI m,UI n):m(m),n(n){
  unsigned t=r.byte();if(t==0)dense=std::make_unique<NCCol>(r,m,n);
  else if(t==1){sparse=true;def=r.idx();if(def>=n)throw std::runtime_error("map default");U k=r.var();if(k>m)throw std::runtime_error("sparse map count");pos.reserve(k);ref.reserve(k);
   for(U j=0;j<k;j++){UI i=r.idx(),a=r.idx();if(i>=m||a>=n||a==def||!pos.empty()&&i<=pos.back())throw std::runtime_error("sparse map");pos.push_back(i);ref.push_back(a);}
  }else throw std::runtime_error("map tag");
 }
 UI get(const std::string&w,UI i)const{
  if(i>=m)throw std::out_of_range("map");if(!sparse)return dense->get(w,i);
  auto a=std::lower_bound(pos.begin(),pos.end(),i);return a!=pos.end()&&*a==i?ref[a-pos.begin()]:def;
 }
 U payload()const{return checked(W(pos.capacity()+ref.capacity())*sizeof(UI)+(dense?sizeof(NCCol):0));}
};
struct NCTable{
 UI m,n;std::vector<NCCol>C;std::unique_ptr<NCMap>M;
 NCTable(NRead&r,UI m,const std::vector<UI>&limits):m(m),n(m){
  unsigned tag=r.byte();if(tag==1){n=r.count();if(n>m)throw std::runtime_error("row dictionary");}
  else if(tag!=0)throw std::runtime_error("table tag");
  C.reserve(limits.size());for(UI z:limits)C.emplace_back(r,n,z);
  if(tag==1)M=std::make_unique<NCMap>(r,m,n);
 }
 UI get(const std::string&w,UI i,unsigned j)const{return C.at(j).get(w,M?M->get(w,i):i);}
 U payload()const{return checked(W(C.capacity())*sizeof(NCCol)+(M?sizeof(NCMap)+M->payload():0));}
};
struct NBase{
 std::string w;unsigned mode;U K,maxden=0,maxgate=0;std::string digest;UI start;
 std::vector<std::pair<U,U>>rows,gates;std::vector<UI>counts;std::vector<NCTable>T,O;
 explicit NBase(std::string z):w(std::move(z)){
  if(w.size()<37||w.compare(0,4,"NCM1"))throw std::runtime_error("NCM1");NRead r{w};r.p=4;mode=r.byte();if(mode>1)throw std::runtime_error("NCM1 layout");
  size_t k=r.take(32);digest=w.substr(k,32);K=r.var();UI nr=r.count(),ng=r.count();
  for(UI i=0;i<nr;i++){U a=r.var(),b=r.var();if(!a||!b||std::gcd(a,b)!=1)throw std::runtime_error("base odds");auto p=std::make_pair(a,b);if(!rows.empty()&&p<=rows.back())throw std::runtime_error("odds order");rows.push_back(p);maxden=std::max(maxden,checked(W(a)+b));}
  for(UI i=0;i<ng;i++){U a=r.var(),b=r.var();if(!a||std::gcd(a,b)!=1)throw std::runtime_error("gate odds");auto p=std::make_pair(a,b);if(!gates.empty()&&p<=gates.back())throw std::runtime_error("gate order");gates.push_back(p);maxgate=std::max(maxgate,checked(W(a)+b));}
  for(unsigned p=0;p<(mode?8:1);p++)counts.push_back(r.count());start=r.idx();if(start>=counts[0])throw std::runtime_error("initial state");
  for(unsigned p=0;p<counts.size();p++){
   UI n=counts[p],d=counts[(p+1)%counts.size()];T.emplace_back(r,n,std::vector<UI>{d,d});
   std::vector<UI>lim;if(!mode){lim.assign(8,nr);lim.push_back(ng);}else if(!p)lim={nr,ng};else lim={nr};
   O.emplace_back(r,n,lim);
  }
  if(r.p!=w.size())throw std::runtime_error("NCM1 trailing bytes");
 }
 std::pair<U,U> row(UI s,unsigned p)const{return rows[O[mode?p:0].get(w,s,mode?0:p)];}
 std::pair<U,U> gate(UI s)const{return gates[O[0].get(w,s,mode?1:8)];}
 UI ch(UI s,unsigned p,unsigned b)const{return T[mode?p:0].get(w,s,b);}
 UI advance(UI s,unsigned c)const{for(unsigned p=0;p<8;p++)s=ch(s,p,(c>>(7-p))&1);return s;}
 R byteprob(UI s,unsigned c)const{
  R z=one();for(unsigned p=0;p<8;p++){auto [a,b]=row(s,p);unsigned k=(c>>(7-p))&1;z=rat(z,k?b:a,a+b);s=ch(s,p,k);}return z;
 }
 Q exactprob(UI s,unsigned c)const{
  Big n=1,d=1;for(unsigned p=0;p<8;p++){auto [a,b]=row(s,p);unsigned k=(c>>(7-p))&1;n*=k?b:a;d*=a+b;s=ch(s,p,k);}return Q(n,d);
 }
 std::array<R,256> vec(UI s)const{
  std::array<R,256>Z{};auto rec=[&](auto&self,UI u,unsigned p,unsigned a,R v)->void{
   if(p==8){Z[a]=v;return;}auto [x,y]=row(u,p);self(self,ch(u,p,0),p+1,a*2,rat(v,x,x+y));self(self,ch(u,p,1),p+1,a*2+1,rat(v,y,x+y));
  };rec(rec,s,0,0,one());return Z;
 }
 unsigned literal(UI&s,std::mt19937_64&r)const{
  unsigned c=0;for(unsigned p=0;p<8;p++){auto [a,b]=row(s,p);unsigned k=below(r,a+b)>=a;c=c*2+k;s=ch(s,p,k);}return c;
 }
 U named_payload()const{
  W z=W(w.capacity())+digest.capacity()+W(rows.capacity()+gates.capacity())*sizeof(std::pair<U,U>)+W(counts.capacity())*sizeof(UI)+W(T.capacity()+O.capacity())*sizeof(NCTable);
  for(auto&q:T)z+=q.payload();for(auto&q:O)z+=q.payload();return checked(z);
 }
};
// Joint deterministic context/gate equivalence independent of any
// source contents or latent COPY segmentation.
struct Pair{UI a,b;uint8_t p;bool operator==(const Pair&o)const{return a==o.a&&b==o.b&&p==o.p;}};
struct PairHash{size_t operator()(const Pair&q)const{return (size_t(q.a)*0x9e3779b97f4a7c15ULL)^(size_t(q.b)*0xbf58476d1ce4e5b9ULL)^q.p;}};
static U verify(const NBase&A,const NBase&B){
 if(A.digest!=B.digest||A.K!=B.K)throw std::runtime_error("machine provenance");
 std::unordered_set<Pair,PairHash>D;std::vector<Pair>Q{{A.start,B.start,0}};D.insert(Q[0]);
 for(size_t i=0;i<Q.size();i++){
  Pair q=Q[i];if(A.row(q.a,q.p)!=B.row(q.b,q.p)||!q.p&&A.gate(q.a)!=B.gate(q.b))throw std::runtime_error("native joint output equivalence");
  for(unsigned b=0;b<2;b++){Pair z{A.ch(q.a,q.p,b),B.ch(q.b,q.p,b),uint8_t((q.p+1)%8)};if(D.insert(z).second)Q.push_back(z);}
 }
 return Q.size();
}

static U n_admit(const NBase&B,U H,U cap){
 if(!B.K)throw std::invalid_argument("base-only caller uses raw machine, no COPY source state");
 U L=std::min(B.K,H);if((W(L)+1)*2*sizeof(R)>cap)throw std::length_error("pending state bytes");
 W per=W(8)*bbits(B.maxden)+bbits(B.maxgate)+bbits(intervals(H,B.K))+64+8*W(L),limit=W(std::numeric_limits<I>::max()/4)-4096;
 if(W(H)>limit/per)throw std::length_error("scaled exponent horizon");return L;
}
struct NObserver{
 const NBase&B;Source S;UI state;U L;R A=one(),T=one();std::vector<R>P,Qp;U peak_active=0,gate_launch_opps=0;
 bool open=false;Big draw=0;unsigned draw_bits=0;
 NObserver(const NBase&B,U H,U cap,U ring,bool keep,U pending):B(B),S(B.K,H,cap,ring,keep),state(B.start),L(n_admit(B,H,pending)),P(L+1),Qp(L+1){}
 R literal_mass()const{auto [a,b]=B.gate(state);return S.t&&b?rat(A,a,a+b):A;}
 R new_copy()const{auto [a,b]=B.gate(state);return S.t&&b?rat(rat(A,b,a+b),1,intervals(S.t,B.K)):R{};}
 template<class Fn>void each(Fn&&f){R v=new_copy();if(v.hi.m)f(U(0),v);for(U l=1;l<L&&l<=S.t;l++)if(P[l].hi.m)f(l,P[l]);}
 R observe(unsigned c){
  if(c>=256||S.t>=S.H||open)throw std::invalid_argument("raw observer/entropy");
  R l=times(literal_mass(),B.byteprob(state,c)),a=l,t=l;std::fill(Qp.begin(),Qp.end(),R{});U active=0;
  each([&](U i,R v){CF z=S.extension(i,c);
   if(z.count)a=plus(a,scaleR(v,z.count));if(z.total)t=plus(t,scaleR(v,z.total));
   if(z.total>z.count){if(i+1>=L)throw std::runtime_error("pending cap");Qp[i+1]=v;active++;}
  });
  R p=probRatio(t,T);gate_launch_opps+=bool(S.t&&B.gate(state).second);A=a;T=t;P.swap(Qp);state=B.advance(state,c);S.append(c);peak_active=std::max(peak_active,active);return p;
 }
 std::array<R,256> weights(){
  auto z=B.vec(state);R l=literal_mass();for(auto&v:z)v=times(v,l);
  each([&](U i,R v){auto C=S.all(i);for(unsigned c=0;c<256;c++)if(C[c].total)z[c]=plus(z[c],scaleR(v,C[c].total));});return z;
 }
 U named_payload()const{return checked(W(B.named_payload())+S.payload()+W(P.capacity()+Qp.capacity())*sizeof(R));}
};
// Exact dynamic-gate fallback replays only observed prefix and
// launch gate from the then-current phase0 state; old pending prior
// coefficients are frozen, never use current gate to reweight.
struct NExact{
 const NBase&B;std::string_view raw;UI state;U t=0,L;Big A=1,T=1;std::vector<Big>P,Qp;Q mass=Q(1,1);
 NExact(const NBase&B,std::string_view x,U H):B(B),raw(x),state(B.start),L(std::min(B.K,H)),P(L+1),Qp(L+1){}
 Q next(unsigned c,bool commit){
  Q q=B.exactprob(state,c);Big D=q.d,l=A*q.n,f=0;auto [a0,b]=B.gate(state);
  if(t&&b){U N=intervals(t,B.K);D*=a0+b;D*=N;l*=a0;l*=N;f=A*b*q.d;}
  Big a=l,z=l;std::fill(Qp.begin(),Qp.end(),Big(0));
  auto use=[&](U i,const Big&v){CF r=direct_count(raw,t,i,c,B.K);a+=v*r.count;z+=v*r.total;if(r.total>r.count){if(i+1>=Qp.size())throw std::runtime_error("exact pending cap");Qp[i+1]=v;}};
  if(f!=0)use(0,f);for(U i=1;i<L&&i<=t;i++)if(P[i]!=0)use(i,P[i]*D);
  Q p(z,T*D);
  if(commit){if(t>=raw.size()||uint8_t(raw[t])!=c)throw std::runtime_error("exact prefix");
   Big g=a;for(auto&v:Qp)g=bgcd(g,v);A=a/g;T=z/g;for(auto&v:Qp)v/=g;P.swap(Qp);state=B.advance(state,c);t++;mass=qtimes(mass,p);}
  return p;
 }
 void replay(){while(t<raw.size())next(uint8_t(raw[t]),true);}
 Q complete()const{return qtimes(mass,Q(A,T));}
 std::array<Q,256> cdf(){std::array<Q,256>Z;Q s;for(unsigned c=0;c<256;c++){s=qplus(s,next(c,false));Z[c]=s;}if(cmpQ(s,Q(1,1)))throw std::runtime_error("proper dynamic gate CDF");return Z;}
};
static W n_exact_bound(const NBase&B,U n){
 U d=bbits(B.maxden),a=bbits(B.maxgate),i=bbits(intervals(n+1,B.K));return W(n)*(8*U(d)+a+i+2)+255*U(d)+a+i+256;
}
static Sample n_sample(NObserver&O,std::mt19937_64&r,U replay,U bits,unsigned random_cap){
 if(O.S.t>=O.S.H)throw std::length_error("external generation horizon");
 if(!O.open){if(random_cap<64)throw std::invalid_argument("random bits");O.draw=Big(r());O.draw_bits=64;O.open=true;}
 auto commit=[&](int c,bool ex){O.open=false;O.observe(c);return Sample{c,ex,false};};
 if(O.draw_bits==64){
  U k=U(O.draw.get_ui());auto w=O.weights();std::array<R,257>pre{},suf{};
  for(int c=0;c<256;c++)pre[c+1]=plus(pre[c],w[c]);for(int c=255;c>=0;c--)suf[c]=plus(w[c],suf[c+1]);
  R lo{};for(int c=0;c<256;c++){R hi=cut(pre[c+1],suf[c+1]);if(cmpW(k,-64,lo.hi.m,lo.hi.e)>=0&&cmpW(W(k)+1,-64,hi.lo.m,hi.lo.e)<=0)return commit(c,false);lo=hi;}
 }
 if(!O.S.retain||O.S.t>replay||n_exact_bound(O.B,O.S.t)>bits)return {-1,false,true};
 NExact E(O.B,O.S.raw,O.S.H);E.replay();auto C=E.cdf();
 for(;;){Big d=Big(1)<<O.draw_bits;Q lo;
  for(int c=0;c<256;c++){const Q&hi=C[c];if(O.draw*lo.d>=lo.n*d&&(O.draw+1)*hi.d<=hi.n*d)return commit(c,true);lo=hi;}
  if(O.draw_bits>=random_cap)return {-1,true,true};O.draw=(O.draw<<1)|(r()&1);O.draw_bits++;
 }
}
struct NLatent{
 const NBase&B;Source S;UI state;std::string pending;size_t at=0;U copies=0;
 NLatent(const NBase&B,U H,U cap,U ring,bool keep):B(B),S(B.K,H,cap,ring,keep),state(B.start){}
 unsigned next(std::mt19937_64&r){
  if(S.t>=S.H)throw std::length_error("external frame");unsigned c;
  if(at==pending.size()){
   pending.clear();at=0;auto [a,b]=B.gate(state);
   if(S.t&&b&&below(r,a+b)>=a){
    copies++;
    if(!S.retain)pending=S.sample_word(r);
    else{U k=std::min(B.K,S.t),v=below(r,intervals(S.t,B.K)),full=checked(W(S.t-k+1)*k),i,n;
     if(v<full){i=v/k;n=v%k+1;}else{v-=full;i=S.t-k+1;for(n=k-1;v>=n;n--,i++)v-=n;n=v+1;}pending=S.raw.substr(i,n);}
   }
  }
  if(at<pending.size()){c=uint8_t(pending[at++]);state=B.advance(state,c);}else c=B.literal(state,r);
  S.append(c);return c;
 }
};
static bool n_sameS(S a,S b){return a.m==b.m&&a.e==b.e;}
static bool n_sameR(R a,R b){return n_sameS(a.lo,b.lo)&&n_sameS(a.hi,b.hi);}
struct Witness{UI s;uint8_t p;size_t parent;uint8_t bit;};
static std::string gate_witness(const NBase&B){
 // CP-only deterministic shortest noninitial gate difference,
 // no query/answer data. Include phase to preserve byte boundaries.
 std::vector<Witness>Q{{B.start,0,size_t(-1),0}};std::unordered_map<U,size_t>D{{U(B.start)*8,0}};auto init=B.gate(B.start);
 for(size_t i=0;i<Q.size();i++){
  auto z=Q[i];
  if(!z.p&&i&&B.gate(z.s)!=init){
   std::vector<unsigned>bits;size_t k=i;while(Q[k].parent!=size_t(-1)){bits.push_back(Q[k].bit);k=Q[k].parent;}
   std::reverse(bits.begin(),bits.end());if(bits.empty()||bits.size()%8)throw std::runtime_error("byte witness");
   std::string w;for(size_t k=0;k<bits.size();k+=8){unsigned c=0;for(size_t j=0;j<8;j++)c=c*2+bits[k+j];w.push_back(char(c));}return w;
  }
  for(unsigned b=0;b<2;b++){UI s=B.ch(z.s,z.p,b);uint8_t p=(z.p+1)%8;U k=U(s)*8+p;if(D.emplace(k,Q.size()).second)Q.push_back({s,p,i,uint8_t(b)});}
 }
 return {};
}

static void native_control(const NBase&D,const NBase&M){
 auto begin=Clock::now();U pairs=verify(D,M);double verify_s=elapsed(begin);std::string w=gate_witness(M);
 if(w.empty())throw std::runtime_error("no reachable varying gate control");
 // Source and query bytes manufactured only from CP transition
 // witness, unrelated to any natural document. At gate witness,
 // source already nonempty, old/new launch laws exercise variation.
 std::string x=w+w;for(U i=0;i<2*M.K;i++)x.push_back(char((i%2)?uint8_t(w[0]):unsigned(i%256)));
 U H=x.size()+1,L=std::min(H,M.K),cap=checked(W(1)+intervals(H,M.K)),ring=ring_bound(L),pb=checked((W(L)+1)*2*sizeof(R));
 NObserver A(D,H,cap,ring,false,pb),B(M,H,cap,ring,false,pb);NExact E(D,x,H);U checks=0,full=0;std::set<std::pair<U,U>>G;
 for(U i=0;i<x.size();i++){
  auto g=D.gate(A.state);if(i)G.insert(g);if(g!=M.gate(B.state))throw std::runtime_error("dynamic gate state");
  if(i==0||i==w.size()||i==2*w.size()){
   auto a=A.weights(),b=B.weights();for(unsigned c=0;c<256;c++){
    R p=probRatio(a[c],A.T),q=probRatio(b[c],B.T);if(!n_sameR(p,q)||!encloses(p,E.next(c,false)))throw std::runtime_error("native full law");checks++;
   }full++;
  }
  unsigned c=uint8_t(x[i]);Q p=E.next(c,true);R a=A.observe(c),b=B.observe(c);
  if(!n_sameR(a,b)||!n_sameR(A.A,B.A)||!n_sameR(A.T,B.T)||!encloses(a,p)||!encloses(A.A,E.complete())||!encloses(A.T,E.mass))throw std::runtime_error("dynamic gate source enclosure");
  checks+=3;
 }
 if(G.size()<2||!A.S.raw.empty()||!B.S.raw.empty())throw std::runtime_error("actual varying gate/source control");
 // Same exact latent free generator from two machines, raw interval
 // mode uses same RNG decisions. No sampling quality claim.
 U seed=0;for(unsigned i=0;i<8;i++)seed|=U(uint8_t(M.digest[i]))<<(8*i);
 std::mt19937_64 r(seed),r2(seed);NLatent L0(D,H,0,0,true),L1(M,H,0,0,true);
 for(U i=0;i<H;i++)if(L0.next(r)!=L1.next(r2))throw std::runtime_error("exact sampled raw equality");
 if(L0.copies!=L1.copies)throw std::runtime_error("copy sample equality");
 // In-process exact conditional entropy branch when a rational cut
 // lies strictly inside a 64-bit uniform bin on this CP-only prefix.
 U m=std::min<U>(x.size(),w.size()+M.K+1);NObserver O(M,H,cap,ring,true,pb);for(U i=0;i<m;i++)O.observe(uint8_t(x[i]));
 NExact F0(M,std::string_view(x.data(),m),H);F0.replay();auto C=F0.cdf();int q=-1;
 for(int c=0;c<255;c++){Big z=C[c].n<<64;if(z%C[c].d!=0){O.draw=z/C[c].d;O.draw_bits=64;O.open=true;q=c;break;}}
 bool entropy=false;
 if(q>=0){
  Big old=O.draw;std::mt19937_64 rr(seed);auto s=n_sample(O,rr,0,0,64);
  if(!s.deferred||O.draw!=old||O.S.t!=m)throw std::runtime_error("same entropy deferred");
  s=n_sample(O,rr,m,checked(n_exact_bound(M,m)),65+mpz_sizeinbase(C[q].d.get_mpz_t(),2));
  if(s.deferred||!s.exact_fallback||O.S.t!=m+1)throw std::runtime_error("dynamic exact fallback");
  Q lo=s.byte?C[s.byte-1]:Q{};Big z=Big(1)<<O.draw_bits;if(O.draw*lo.d<lo.n*z||(O.draw+1)*C[s.byte].d>C[s.byte].n*z)throw std::runtime_error("same bin");
  entropy=true;
 }
 std::cout<<"{\"scope\":\"actual frozen CIG CP-only all-history native equivalence and constructed dynamic gate COPY control\",\"reachable_native_product_pairs\":"<<pairs<<",\"native_equivalence_seconds\":"<<verify_s
  <<",\"direct_sidecar_bytes\":"<<D.w.size()<<",\"minimal_sidecar_bytes\":"<<M.w.size()<<",\"direct_named_base_payload\":"<<D.named_payload()<<",\"minimal_named_base_payload\":"<<M.named_payload()
  <<",\"gate_witness_bytes\":"<<w.size()<<",\"constructed_query_bytes\":"<<x.size()<<",\"encountered_gate_rows\":"<<G.size()<<",\"source_observer_exact_checks\":"<<checks<<",\"full_next_laws\":"<<full
  <<",\"gate_launch_opportunities\":"<<B.gate_launch_opps<<",\"peak_pending\":"<<B.peak_active<<",\"pending_payload_bytes\":"<<pb<<",\"same_sampled_raw_bytes\":"<<H<<",\"sampled_copy_ops\":"<<L0.copies
  <<",\"exact_entropy_branch\":"<<(entropy?"true":"false")<<",\"raw_source_state_retained\":"<<B.S.raw.size()<<",\"source_named_peak\":"<<B.S.peak_payload
  <<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;
}
int main(int argc,char**argv){
 try{
 if(argc!=3)throw std::invalid_argument("direct NCM1, minimal NCM1 frozen sidecars");
 NBase D(read(argv[1])),M(read(argv[2]));native_control(D,M);return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

