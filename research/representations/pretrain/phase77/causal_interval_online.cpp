// Native proper CIC1 online raw observer. Source grows exactly by
// each emitted byte. Reuse root directed positive scaled intervals.
#define main causal_interval_copy_offline_main
#include "causal_interval_copy.cpp"
#undef main
#include <gmpxx.h>
#include <deque>
#include <random>
#include <numeric>
#include <cmath>
#include <sys/resource.h>
using Big=mpz_class;
using UI=uint32_t;
static U checked(W x){if(x>std::numeric_limits<U>::max())throw std::overflow_error("native count width");return U(x);}
static U le(const std::string&b,size_t p,unsigned n){
 if(p>b.size()||n>b.size()-p||n>8)throw std::runtime_error("truncated compiled AC");U x=0;
 for(unsigned i=0;i<n;i++)x|=U(uint8_t(b[p+i]))<<(8*i);return x;
}
static int bitsW(W x){if(!x)return 0;U h=U(x>>64);return h?128-__builtin_clzll(h):64-__builtin_clzll(U(x));}
static int cmpW(W a,I ea,W b,I eb){
 if(!a||!b)return a?1:b?-1:0;int ka=bitsW(a),kb=bitsW(b);__int128 A=__int128(ea)+ka,B=__int128(eb)+kb;
 if(A!=B)return A>B?1:-1;if(ka<kb)a<<=kb-ka;else if(kb<ka)b<<=ka-kb;return a>b?1:a<b?-1:0;
}
static int cmpS(S a,S b){return cmpW(a.m,a.e,b.m,b.e);}
static S divideS(S a,S b,bool up){
 if(!b.m)throw std::domain_error("zero interval denominator");if(!a.m)return {};
 W z=W(a.m)<<64,q=z/b.m;if(up&&z%b.m)++q;return norm(q,a.e-b.e-64,up);
}
static R probRatio(R a,R b){
 if(!b.lo.m)throw std::domain_error("positive prefix mass");S l=divideS(a.lo,b.hi,false),h=divideS(a.hi,b.lo,true);
 S one0=integer(1);if(cmpS(h,one0)>0)h=one0;return {l,h};
}
static R cut(R a,R b){
 // Cumulative prefix mass / (prefix+complement). Directed coupled
 // endpoints, not subtraction of rounded cumulative weights.
 S l=a.lo.m?divideS(a.lo,add(a.lo,b.hi,true),false):S{};
 S h=a.hi.m?divideS(a.hi,add(a.hi,b.lo,false),true):S{};
 S o=integer(1);if(cmpS(h,o)>0)h=o;return {l,h};
}
static bool rel_ok(R x,U en,U ed){
 if(!ed||en>std::numeric_limits<U>::max()-ed)throw std::invalid_argument("relative interval contract");
 return x.lo.m?cmpW(W(x.hi.m)*ed,x.hi.e,W(x.lo.m)*(ed+en),x.lo.e)<=0:!x.hi.m;
}
static R scaleR(R x,U v){return rat(x,v,1);}
static U below(std::mt19937_64&r,U n){
 if(!n)throw std::domain_error("nonempty integer sample");U t=(U(0)-n)%n,z;do{z=r();}while(z<t);return z%n;
}
static Big bgcd(Big a,Big b){while(b!=0){Big r=a%b;a=b;b=r;}return a;}
struct Q {Big n=0,d=1;Q()=default;Q(Big x,Big y):n(std::move(x)),d(std::move(y)){
 if(n<0||d<=0)throw std::domain_error("nonnegative fraction");Big g=bgcd(n,d);n/=g;d/=g;
}};
static Q qplus(const Q&a,const Q&b){return Q(a.n*b.d+b.n*a.d,a.d*b.d);}
static Q qtimes(const Q&a,const Q&b){return Q(a.n*b.n,a.d*b.d);}
static int cmpQ(const Q&a,const Q&b){Big z=a.n*b.d-b.n*a.d;return z>0?1:z<0?-1:0;}
static bool encloses(R v,const Q&x){
 auto cmp=[&](S a){if(!a.m)return x.n? -1:0;Big l=Big(a.m)*x.d,r=x.n;if(a.e>=0)l<<=a.e;else r<<=-a.e;return l>r?1:l<r?-1:0;};
 return cmp(v.lo)<=0&&cmp(v.hi)>=0;
}
static unsigned bbits(U x){return x?64-__builtin_clzll(x):0;}
static unsigned long long rss(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss;}
struct Base {
 std::string w;U K,a,b,T;UI states,rows,start;unsigned ws,wr,ww;size_t p0,p1,po,pw;U maxden=0;
 explicit Base(std::string z):w(std::move(z)){
  if(w.size()<75||w.compare(0,4,"CBA1"))throw std::runtime_error("CBA1");
  K=le(w,4,8);a=le(w,12,8);b=le(w,20,8);T=checked(W(a)+b);
  states=le(w,28,4);rows=le(w,32,4);start=le(w,36,4);ws=le(w,40,1);wr=le(w,41,1);ww=le(w,42,1);
  auto ok=[](unsigned q){return q==1||q==2||q==4||q==8;};
  if(!K||!a||!states||!rows||start>=states||!ok(ws)||!ok(wr)||!ok(ww)||ws>4||wr>4)throw std::runtime_error("compiled ABI");
  W n=W(75)+W(states)*2*ws+W(states)*8*wr+W(rows)*2*ww;if(n!=w.size())throw std::runtime_error("compiled size");
  p0=75;p1=p0+size_t(states)*ws;po=p1+size_t(states)*ws;pw=po+size_t(states)*8*wr;
  for(UI s=0;s<states;s++){if(ch(s,0)>=states||ch(s,1)>=states)throw std::runtime_error("transition");for(int p=0;p<8;p++)if(rowid(s,p)>=rows)throw std::runtime_error("row id");}
  for(UI r=0;r<rows;r++){U x=le(w,pw+size_t(r)*2*ww,ww),y=le(w,pw+(size_t(r)*2+1)*ww,ww);if(!x||!y)throw std::runtime_error("positive odds");maxden=std::max(maxden,checked(W(x)+y));}
 }
 UI ch(UI s,int b)const{return UI(le(w,(b?p1:p0)+size_t(s)*ws,ws));}
 UI rowid(UI s,int p)const{return UI(le(w,po+(size_t(s)*8+p)*wr,wr));}
 std::pair<U,U> row(UI s,int p)const{UI r=rowid(s,p);return {le(w,pw+size_t(r)*2*ww,ww),le(w,pw+(size_t(r)*2+1)*ww,ww)};}
 R byteprob(UI s,unsigned c)const{
  R z=one();for(int p=0;p<8;p++){auto [x,y]=row(s,p);int b=(c>>(7-p))&1;z=rat(z,b?y:x,x+y);s=ch(s,b);}return z;
 }
 Q exactprob(UI s,unsigned c)const{
  Big n=1,d=1;for(int p=0;p<8;p++){auto [x,y]=row(s,p);int b=(c>>(7-p))&1;n*=b?y:x;d*=x+y;s=ch(s,b);}return Q(n,d);
 }
 UI advance(UI s,unsigned c)const{for(int p=0;p<8;p++)s=ch(s,(c>>(7-p))&1);return s;}
 std::array<R,256> vec(UI s)const{
  std::array<R,256> z{};auto rec=[&](auto&self,UI u,int p,unsigned a,R v)->void{
   if(p==8){z[a]=v;return;}auto [x,y]=row(u,p);self(self,ch(u,0),p+1,a*2,rat(v,x,x+y));self(self,ch(u,1),p+1,a*2+1,rat(v,y,x+y));
  };rec(rec,s,0,0,one());return z;
 }
 unsigned literal(UI& s,std::mt19937_64&r)const{
  unsigned c=0;for(int p=0;p<8;p++){auto [x,y]=row(s,p);int b=below(r,x+y)>=x;c=c*2+b;s=ch(s,b);}return c;
 }
};
struct CF{U count=0,total=0;};
static CF direct_count(std::string_view raw,U t,U age,unsigned c,U K){
 U m=t-age,l=age+1;if(l>K||l>m)return {};CF z;
 for(U p=0;p+l<=m;p++){
  if(uint8_t(raw[p+age])!=c||age&&std::memcmp(raw.data()+p,raw.data()+t-age,age))continue;
  z.count++;z.total=checked(W(z.total)+std::min(K,m-p)-age);
 }
 return z;
}
static std::array<CF,256> direct_all(std::string_view raw,U t,U age,U K){
 std::array<CF,256>Z{};U m=t-age,l=age+1;if(l>K||l>m)return Z;
 for(U p=0;p+l<=m;p++)if(!age||!std::memcmp(raw.data()+p,raw.data()+t-age,age)){
  auto&z=Z[uint8_t(raw[p+age])];z.count++;z.total=checked(W(z.total)+std::min(K,m-p)-age);
 }return Z;
}
struct Node{UI first=0,next=0,parent=0;unsigned char byte=0;U count=0,total=0;};
struct Delta{UI id;U c,f;};
struct Frame{U version;std::vector<Delta> d;};
struct Source {
 U K,H,t=0,max_nodes,max_recent;bool retain,indexed;std::string raw;
 std::vector<Node>nodes;std::vector<UI>suffix;std::deque<Frame> recent;U recent_records=0;
 U peak_nodes=0,peak_recent=0,edge_checks=0,index_queries=0,scan_queries=0,scan_bytes=0,updates=0,drops=0,peak_payload=0,peak_scratch=0;
 explicit Source(U K,U H,U cap,U recent_cap,bool keep):K(K),H(H),max_nodes(cap),max_recent(recent_cap),retain(keep),indexed(cap>0){
  if(!K||cap>std::numeric_limits<UI>::max()||!H)throw std::invalid_argument("source/horizon/cap");
  intervals(H,K);U L=std::min(H,K);
  if(indexed&&L>std::numeric_limits<UI>::max()){if(!retain)throw std::length_error("spectrum suffix width");indexed=false;}
  W ring=indexed?W(L)*(W(L)*(L+1)/2+2*W(L)):W(0);
  // Spectrum-only admission must preserve future exact law, because
  // source sequence is not recoverable from finite substring counts.
  if(!keep&&(W(cap)<W(1)+intervals(H,K)||W(recent_cap)<ring))throw std::invalid_argument("spectrum-only future structural admission");
  if(indexed&&W(recent_cap)<ring){if(!retain)throw std::invalid_argument("recent cap");indexed=false;}
  if(indexed)nodes.push_back(Node{});if(!indexed&&!retain)throw std::invalid_argument("no general source fallback");stat();
 }
 U payload()const{
  W x=W(raw.capacity())+W(nodes.capacity())*sizeof(Node)+W(suffix.capacity())*sizeof(UI);
  for(auto &r:recent)x+=W(r.d.capacity())*sizeof(Delta);return checked(x);
 }
 void stat(){peak_payload=std::max(peak_payload,payload());peak_nodes=std::max<U>(peak_nodes,nodes.size());peak_recent=std::max(peak_recent,recent_records);}
 UI find(UI u,unsigned c){
  for(UI v=nodes[u].first;v;v=nodes[v].next){edge_checks++;if(nodes[v].byte==c)return v;}return 0;
 }
 UI child(UI u,unsigned c){
  UI v=find(u,c);if(v)return v;
  if(nodes.size()>=max_nodes)throw std::length_error("trie cap preflight");
  v=UI(nodes.size());Node a;a.parent=u;a.byte=c;a.next=nodes[u].first;nodes.push_back(a);nodes[u].first=v;return v;
 }
 void abandon(){
  if(!retain)throw std::length_error("spectrum cap without raw fallback");
  std::vector<Node>().swap(nodes);std::vector<UI>().swap(suffix);recent.clear();recent_records=0;indexed=false;drops++;
 }
 void append(unsigned c){
  if(t>=H)throw std::length_error("external frame horizon");U L=std::min(K,t+1);
  if(indexed&&W(nodes.size())+L>max_nodes)abandon();
  if(indexed){
   size_t need=nodes.size()+L;if(nodes.capacity()<need){U target=std::min<U>(max_nodes,std::max<U>(need,U(nodes.capacity())*2));peak_scratch=std::max<U>(peak_scratch,checked(W(nodes.capacity())*sizeof(Node)));nodes.reserve(target);}
   std::vector<UI>S;S.reserve(L);S.push_back(child(0,c));for(U j=1;j<L;j++)S.push_back(child(suffix[j-1],c));
   std::vector<Delta> d;W terms=W(L)*(L+1)/2+2*W(L);if(terms>std::numeric_limits<size_t>::max())throw std::length_error("delta scratch");
   d.reserve(size_t(terms));
   for(UI v:S){
    nodes[v].count++;d.push_back({v,1,0});
    for(UI p=v;;p=nodes[p].parent){nodes[p].total++;d.push_back({p,0,1});if(!p)break;}
   }
   peak_scratch=std::max<U>(peak_scratch,checked(W(d.capacity())*sizeof(Delta)+W(S.capacity())*sizeof(UI)));
   std::sort(d.begin(),d.end(),[](auto&a,auto&b){return a.id<b.id;});std::vector<Delta>E;
   for(auto z:d){if(!E.empty()&&E.back().id==z.id){E.back().c+=z.c;E.back().f+=z.f;}else E.push_back(z);}
   peak_scratch=std::max<U>(peak_scratch,checked(W(d.capacity()+E.capacity())*sizeof(Delta)+W(S.capacity())*sizeof(UI)));suffix.swap(S);updates=checked(W(updates)+L);recent_records+=E.size();recent.push_back({t+1,std::move(E)});
   while(!recent.empty()&&recent.front().version<=t+1-std::min(K,t+1)){recent_records-=recent.front().d.size();recent.pop_front();}
   if(recent_records>max_recent)throw std::length_error("recent delta preflight");
   if(nodes[0].total!=intervals(t+1,K))throw std::runtime_error("source count invariant");
  }
  if(retain)raw.push_back(char(c));t++;stat();
 }
 CF old(UI v,U m){
  CF z{nodes[v].count,nodes[v].total};
  for(auto it=recent.rbegin();it!=recent.rend()&&it->version>m;++it){
   auto a=std::lower_bound(it->d.begin(),it->d.end(),v,[](auto&x,UI k){return x.id<k;});
   if(a!=it->d.end()&&a->id==v){if(a->c>z.count||a->f>z.total)throw std::runtime_error("historical count");z.count-=a->c;z.total-=a->f;}
  }
  if(z.count>z.total)throw std::runtime_error("source continuation count");return z;
 }
 CF extension(U l,unsigned c){
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_count(raw,t,l,c,K);}
  index_queries++;UI v=find(l?suffix[l-1]:0,c);return v?old(v,t-l):CF{};
 }
 std::array<CF,256> all(U l){
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_all(raw,t,l,K);}
  index_queries++;std::array<CF,256>Z{};UI u=l?suffix[l-1]:0;for(UI v=nodes[u].first;v;v=nodes[v].next)Z[nodes[v].byte]=old(v,t-l);return Z;
 }
 // Spectrum-only exact spelling sample (complete interval string).
 std::string sample_word(std::mt19937_64&r){
  if(!indexed||!t)throw std::runtime_error("nonempty spectrum");UI u=0;std::string out;
  for(;;){U k=below(r,nodes[u].total);if(k<nodes[u].count)return out;k-=nodes[u].count;UI v=nodes[u].first;
   while(v&&k>=nodes[v].total){k-=nodes[v].total;v=nodes[v].next;}
   if(!v)throw std::runtime_error("spectrum sample");out.push_back(char(nodes[v].byte));u=v;
  }
 }
};
static U admit_l(const Base&B,U H,U pending_bytes){
 U L=std::min(B.K,H);if((W(L)+1)*2*sizeof(R)>pending_bytes||L==std::numeric_limits<U>::max())throw std::length_error("pending payload cap");
 W per=W(8)*bbits(B.maxden)+bbits(B.T)+bbits(intervals(H,B.K))+64+8*W(L);
 W limit=W(std::numeric_limits<I>::max()/4)-4096;if(W(H)>limit/per)throw std::length_error("scaled exponent horizon");
 return L;
}
struct Observer {
 const Base&B;Source S;UI state;U L;R A=one(),T=one();std::vector<R>P,Qp;
 U peak_active=0,steps=0,queries=0;bool open=false;Big draw=0;unsigned draw_bits=0;
 Observer(const Base&B,U H,U cap,U recent,bool raw,U pending_bytes):B(B),S(B.K,H,cap,recent,raw),state(B.start),L(admit_l(B,H,pending_bytes)),P(L+1),Qp(L+1){}
 R literal_mass()const{return S.t&&B.b?rat(A,B.a,B.T):A;}
 R new_copy()const{return S.t&&B.b?rat(rat(A,B.b,B.T),1,intervals(S.t,B.K)):R{};}
 template<class F>void each(F&&f){R v=new_copy();if(v.hi.m)f(U(0),v);for(U l=1;l<L&&l<=S.t;l++)if(P[l].hi.m)f(l,P[l]);}
 R observe(unsigned c){
  if(c>=256||S.t>=S.H||open)throw std::invalid_argument("observer step/pending entropy");
  R l=times(literal_mass(),B.byteprob(state,c)),a=l,t=l;std::fill(Qp.begin(),Qp.end(),R{});U active=0;
  each([&](U i,R v){CF z=S.extension(i,c);if(z.count)a=plus(a,scaleR(v,z.count));if(z.total)t=plus(t,scaleR(v,z.total));
   if(z.total>z.count){if(i+1>=L)throw std::runtime_error("pending cap");Qp[i+1]=v;active++;}
  });
  R p=probRatio(t,T);A=a;T=t;P.swap(Qp);state=B.advance(state,c);S.append(c);steps++;peak_active=std::max(peak_active,active);return p;
 }
 std::array<R,256> weights(){
  R l=literal_mass();auto z=B.vec(state);for(auto&v:z)v=times(v,l);
  each([&](U i,R v){auto C=S.all(i);for(unsigned c=0;c<256;c++)if(C[c].total)z[c]=plus(z[c],scaleR(v,C[c].total));});
  queries++;return z;
 }
 U named_payload()const{return checked(W(B.w.capacity())+S.payload()+W(P.capacity()+Qp.capacity())*sizeof(R));}
};
// Slow exact fallback: no hidden rounding. Replays only authorized raw
// prefix and counts strictly earlier source snapshots. Projective Big
// state and exact per-byte CDF; no use in normal bounded observer.
struct Exact {
 const Base&B;std::string_view raw;UI state;U t=0,L;Big A=1,T=1;std::vector<Big>P,Qp;Q mass=Q(1,1);
 Exact(const Base&B,std::string_view x,U horizon):B(B),raw(x),state(B.start),L(std::min(B.K,horizon)),P(L+1),Qp(L+1){}
 Q advance(unsigned c,bool commit){
  Q q=B.exactprob(state,c);Big D=q.d,l=A*q.n,newc=0;
  if(t&&B.b){U N=intervals(t,B.K);D*=B.T;D*=N;l*=B.a;l*=N;newc=A*B.b*q.d;}
  Big a=l,z=l;std::fill(Qp.begin(),Qp.end(),Big(0));
  auto use=[&](U i,const Big&v){CF r=direct_count(raw,t,i,c,B.K);a+=v*r.count;z+=v*r.total;if(r.total>r.count){if(i+1>=Qp.size())throw std::runtime_error("exact pending cap");Qp[i+1]=v;}};
  if(newc!=0)use(0,newc);for(U i=1;i<L&&i<=t;i++)if(P[i]!=0)use(i,P[i]*D);
  Q p(z,T*D);
  if(commit){Big g=a;for(auto &v:Qp)g=bgcd(g,v);A=a/g;T=z/g;for(auto&v:Qp)v/=g;P.swap(Qp);state=B.advance(state,c);t++;mass=qtimes(mass,p);}
  return p;
 }
 void replay(){while(t<raw.size())advance(uint8_t(raw[t]),true);}
 Q complete()const{return qtimes(mass,Q(A,T));}
 std::array<Q,256> cdf(){std::array<Q,256>Z;Q s;for(unsigned c=0;c<256;c++){s=qplus(s,advance(c,false));Z[c]=s;}if(cmpQ(s,Q(1,1)))throw std::runtime_error("exact proper CDF");return Z;}
};
static W exact_bound(const Base&B,U n){
 U i=bbits(intervals(n+1,B.K)),a=bbits(B.T),d=bbits(B.maxden);
 // State common denominator product and full byte CDF denominator
 // divide T*gate*intervals times product of <=255 bit tree rows.
 return W(n)*(8*U(d)+a+i+2)+255*U(d)+a+i+256;
}
struct Sample {int byte=-1;bool exact_fallback=false;bool deferred=false;};
static Sample sample_next(Observer&O,std::mt19937_64&r,U exact_replay_bytes,U exact_bits,unsigned max_random_bits){
 if(O.S.t>=O.S.H)throw std::length_error("external generation horizon");
 if(!O.open){if(max_random_bits<64)throw std::invalid_argument("native random-word contract");O.draw=Big(r());O.draw_bits=64;O.open=true;}
 auto commit=[&](int c,bool ex){O.open=false;O.observe(c);return Sample{c,ex,false};};
 if(O.draw_bits==64){
  U k=U(O.draw.get_ui());auto w=O.weights();std::array<R,257>pre{},suf{};
  for(int c=0;c<256;c++)pre[c+1]=plus(pre[c],w[c]);for(int c=255;c>=0;c--)suf[c]=plus(w[c],suf[c+1]);
  R loCut{};for(int c=0;c<256;c++){
   R highCut=cut(pre[c+1],suf[c+1]);
   if(cmpW(k,-64,loCut.hi.m,loCut.hi.e)>=0&&cmpW(W(k)+1,-64,highCut.lo.m,highCut.lo.e)<=0)return commit(c,false);
   loCut=highCut;
  }
 }
 // Same sampled uniform bin retained across resource refusal/replay.
 if(!O.S.retain||O.S.t>exact_replay_bytes||exact_bound(O.B,O.S.t)>exact_bits)return {-1,false,true};
 Exact E(O.B,O.S.raw,O.S.H);E.replay();auto C=E.cdf();
 for(;;){Big denom=Big(1)<<O.draw_bits;Q lo;
  for(int c=0;c<256;c++){const Q&h=C[c];if(O.draw*lo.d>=lo.n*denom&&(O.draw+1)*h.d<=h.n*denom)return commit(c,true);lo=h;}
  if(O.draw_bits>=max_random_bits)return {-1,true,true};
  O.draw=(O.draw<<1)|(r()&1);O.draw_bits++;
 }
}
struct Latent {
 const Base&B;Source S;UI state;std::string pending;size_t at=0;U copies=0;
 Latent(const Base&B,U H,U cap,U recent,bool keep):B(B),S(B.K,H,cap,recent,keep),state(B.start){}
 unsigned next(std::mt19937_64&r){
  if(S.t>=S.H)throw std::length_error("external generation horizon");unsigned c;
  if(at==pending.size()){
   pending.clear();at=0;
   if(S.t&&B.b&&below(r,B.T)>=B.a){
    copies++;
    if(!S.retain)pending=S.sample_word(r);
    else{
     U k=std::min(B.K,S.t),v=below(r,intervals(S.t,B.K));U full=checked(W(S.t-k+1)*k),i,n;
     if(v<full){i=v/k;n=v%k+1;}
     else{v-=full;i=S.t-k+1;for(n=k-1;v>=n;n--,i++)v-=n;n=v+1;}
     pending=S.raw.substr(i,n);
    }
   }
  }
  if(at<pending.size()){c=uint8_t(pending[at++]);state=B.advance(state,c);}
  else c=B.literal(state,r);
  S.append(c);return c;
 }
};

static long double rel_width(R x){
 if(!x.lo.m)return x.hi.m?std::numeric_limits<long double>::infinity():0;
 I e=x.hi.e-x.lo.e;if(e>1000)return std::numeric_limits<long double>::infinity();
 return std::ldexp((long double)x.hi.m/(long double)x.lo.m,int(e))-1;
}
static U ring_bound(U L){return checked(W(L)*(W(L)*(L+1)/2+2*W(L)));}
static void printR(R v){std::cout<<"{\"lo_m\":"<<v.lo.m<<",\"lo_e\":"<<v.lo.e<<",\"hi_m\":"<<v.hi.m<<",\"hi_e\":"<<v.hi.e<<"}";}
static void source_json(const Source&s){
 std::cout<<"{\"retained_raw_bytes\":"<<s.raw.size()<<",\"indexed\":"<<(s.indexed?"true":"false")<<",\"nodes\":"<<s.nodes.size()<<",\"peak_nodes\":"<<s.peak_nodes
  <<",\"recent_records\":"<<s.recent_records<<",\"peak_recent_records\":"<<s.peak_recent<<",\"named_payload_peak\":"<<s.peak_payload<<",\"named_scratch_peak\":"<<s.peak_scratch
  <<",\"edge_checks\":"<<s.edge_checks<<",\"index_queries\":"<<s.index_queries<<",\"direct_queries\":"<<s.scan_queries<<",\"direct_prefix_byte_proxy\":"<<s.scan_bytes
  <<",\"source_updates\":"<<s.updates<<",\"index_drops\":"<<s.drops<<"}";
}
static void control(const Base&B){
 auto begin=Clock::now();U K=B.K,H=checked(W(3)*K+5),L=std::min(H,K),rn=ring_bound(L),cap=checked(W(1)+intervals(H,K)),pb=checked(W(L+1)*2*sizeof(R));
 if(cap>std::numeric_limits<UI>::max())throw std::length_error("explicit constructed control too large");
 std::string x;for(U i=0;i<H;i++)x.push_back(char((i<2*K?i%K:i)%256));
 Observer direct(B,H,0,0,true,pb),trie(B,H,cap,rn,true,pb),spectrum(B,H,cap,rn,false,pb),drop(B,H,checked(W(1)+intervals(K,K)),rn,true,pb);
 std::vector<Observer*>V{&direct,&trie,&spectrum,&drop};Exact E(B,x,H);
 U checks=0,full=0;long double maxrel=0;
 for(U i=0;i<H;i++){
  if(i==0||i==K||i==2*K){
   std::vector<std::array<R,256>> Z;for(auto*o:V)Z.push_back(o->weights());
   for(unsigned c=0;c<256;c++){Q p=E.advance(c,false);for(size_t j=0;j<V.size();j++){
     R r=probRatio(Z[j][c],V[j]->T);if(!encloses(r,p))throw std::runtime_error("full law enclosure");checks++;maxrel=std::max(maxrel,rel_width(r));
   }}full++;
  }
  Q p=E.advance(uint8_t(x[i]),true);for(auto*o:V){R r=o->observe(uint8_t(x[i]));
   if(!encloses(r,p)||!encloses(o->T,E.mass)||!encloses(o->A,E.complete()))throw std::runtime_error("online complete/censored enclosure");
   // A user contract of 1/H relative width implies <1 nat cumulative
   // conditional log-ratio error. Here only exercise exact comparison,
   // not choose a probability quality threshold.
   if(!rel_ok(r,1,H))throw std::runtime_error("constructed relative interval check");
   checks+=3;maxrel=std::max(maxrel,rel_width(r));
  }
 }
 if(!spectrum.S.raw.empty()||!drop.S.drops)throw std::runtime_error("spectrum/drop control path");
 // Exact conditional sampler ambiguity: inject dyadic bin containing
 // an actual rational CDF cut to exercise retained entropy (not a
 // statistical sample). No new source data.
 U m=K+1;Observer O(B,H,cap,rn,true,pb);for(U i=0;i<m;i++)O.observe(uint8_t(x[i]));
 Exact E0(B,std::string_view(x.data(),m),H);E0.replay();auto C=E0.cdf();int q=-1;
 for(int c=0;c<255;c++){Big z=C[c].n<<64;if(z%C[c].d!=0){O.draw=z/C[c].d;O.draw_bits=64;O.open=true;q=c;break;}}
 if(q<0)throw std::runtime_error("no non-dyadic exact control cut");
 Big old=O.draw;U seed=le(B.w,43,8);std::mt19937_64 rng(seed);
 Sample no=sample_next(O,rng,0,0,64);if(!no.deferred||O.draw!=old||O.draw_bits!=64||O.S.t!=m)throw std::runtime_error("entropy suspension");
 unsigned maxbits=65+mpz_sizeinbase(C[q].d.get_mpz_t(),2);
 Sample yes=sample_next(O,rng,m,checked(exact_bound(B,m)),maxbits);
 if(yes.deferred||!yes.exact_fallback||O.S.t!=m+1)throw std::runtime_error("exact entropy refinement control");
 Q low=yes.byte?C[yes.byte-1]:Q{};const Q&hi=C[yes.byte];Big d=Big(1)<<O.draw_bits;
 if(O.draw*low.d<low.n*d||(O.draw+1)*hi.d>hi.n*d)throw std::runtime_error("same exact uniform bin");
 // Exact free latent generator (no posterior needed from empty)
 // tested with both raw interval and spectrum spelling source.
 Latent R(B,H,0,0,true),S(B,H,cap,rn,false);std::mt19937_64 r0(seed),r1(seed);
 for(U i=0;i<H;i++){R.next(r0);S.next(r1);}
 if(R.S.t!=H||S.S.t!=H||!S.S.raw.empty())throw std::runtime_error("exact free generation");
 std::cout<<"{\"scope\":\"CP-only constructed native control, no natural quality/throughput\",\"horizon\":"<<H<<",\"K\":"<<K<<",\"a\":"<<B.a<<",\"b\":"<<B.b
  <<",\"derived_base_bytes\":"<<B.w.size()<<",\"base_states\":"<<B.states<<",\"base_probability_rows\":"<<B.rows
  <<",\"exact_enclosure_checks\":"<<checks<<",\"full_byte_laws_at_prefixes\":"<<full<<",\"max_relative_width_fp_report\":"<<double(maxrel)
  <<",\"deferred_entropy_retained\":true,\"exact_sample_fallback\":true,\"refined_random_bits\":"<<O.draw_bits
  <<",\"latent_raw_copies\":"<<R.copies<<",\"latent_spectrum_copies\":"<<S.copies<<",\"pending_payload_bytes\":"<<pb
  <<",\"direct\":";source_json(direct.S);std::cout<<",\"trie\":";source_json(trie.S);std::cout<<",\"spectrum\":";source_json(spectrum.S);std::cout<<",\"drop\":";source_json(drop.S);
 std::cout<<",\"seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;
}
#ifndef CIC_ONLINE_NO_MAIN
// Native externally framed online observation and generation APIs.
// Caller provides approved input identity/admission and explicit
// resource/accuracy contracts. No data fetch or default benchmark.
int main(int argc,char**argv){
 try{
 if(argc<3)throw std::invalid_argument("compiled sidecar, control/trace/latent/conditional");
 auto begin=Clock::now();Base B(read(argv[1]));std::string mode=argv[2];double prep=elapsed(begin);
 if(mode=="control"&&argc==3){control(B);return 0;}
 if(mode=="trace"&&argc==10){
  std::string x=read(argv[3]);U H=std::stoull(argv[4]),cap=std::stoull(argv[5]),ring=std::stoull(argv[6]),keep=std::stoull(argv[7]),en=std::stoull(argv[8]),ed=std::stoull(argv[9]);
  if(x.size()>H||keep>1)throw std::invalid_argument("framed observation");
  U pb=checked((W(std::min(H,B.K))+1)*2*sizeof(R));Observer O(B,H,cap,ring,keep,pb);U good=0;
  auto t=Clock::now();for(unsigned char c:x){R p=O.observe(c);good+=rel_ok(p,en,ed);}
  std::cout<<"{\"scope\":\"one causal observed-only trace; every byte appended after prediction\",\"bytes\":"<<x.size()<<",\"within_relative_contract\":"<<good<<",\"complete_boundary_mass\":";printR(O.A);std::cout<<",\"censored_prefix_mass\":";printR(O.T);
  std::cout<<",\"actual_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"base_load_seconds\":"<<prep<<",\"named_payload\":"<<O.named_payload()<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";source_json(O.S);std::cout<<"}"<<std::endl;return 0;
 }
 if(mode=="latent"&&argc==8){
  U H=std::stoull(argv[3]),cap=std::stoull(argv[4]),ring=std::stoull(argv[5]),keep=std::stoull(argv[6]),seed=std::stoull(argv[7]);if(keep>1)throw std::invalid_argument("raw retain");
  Latent O(B,H,cap,ring,keep);std::mt19937_64 r(seed);auto t=Clock::now();std::string out;out.reserve(H);for(U i=0;i<H;i++)out.push_back(char(O.next(r)));
  std::cout<<"{\"scope\":\"exact free raw latent generation, external length censor\",\"bytes\":"<<H<<",\"output_buffer_bytes\":"<<out.capacity()<<",\"copies\":"<<O.copies<<",\"generation_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";source_json(O.S);std::cout<<"}"<<std::endl;return 0;
 }
 if(mode=="conditional"&&argc==12){
  std::string x=read(argv[3]);U H=std::stoull(argv[4]),cap=std::stoull(argv[5]),ring=std::stoull(argv[6]),keep=std::stoull(argv[7]),seed=std::stoull(argv[8]),replay=std::stoull(argv[9]),bits=std::stoull(argv[10]);unsigned rbits=std::stoul(argv[11]);
  if(x.size()>H||keep>1)throw std::invalid_argument("framed conditional");
  U pb=checked((W(std::min(H,B.K))+1)*2*sizeof(R));Observer O(B,H,cap,ring,keep,pb);std::mt19937_64 r(seed);
  auto t=Clock::now();for(unsigned char c:x)O.observe(c);double observed=elapsed(t);t=Clock::now();U exact=0;bool suspended=false;
  std::string out;out.reserve(H-x.size());while(O.S.t<H){Sample s=sample_next(O,r,replay,bits,rbits);exact+=s.exact_fallback;if(s.deferred){suspended=true;break;}out.push_back(char(s.byte));}
  std::cout<<"{\"scope\":\"conditional exact raw generation or suspension with retained uniform bin\",\"observed_bytes\":"<<x.size()<<",\"generated_bytes\":"<<O.S.t-x.size()<<",\"output_buffer_bytes\":"<<out.capacity()<<",\"exact_fallbacks\":"<<exact<<",\"suspended\":"<<(suspended?"true":"false")<<",\"pending_random_bits\":"<<(O.open?O.draw_bits:0)<<",\"observe_seconds\":"<<observed<<",\"generate_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";source_json(O.S);std::cout<<"}"<<std::endl;return suspended?2:0;
 }
 throw std::invalid_argument("explicit mode arguments");
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

#endif // CIC_ONLINE_NO_MAIN

