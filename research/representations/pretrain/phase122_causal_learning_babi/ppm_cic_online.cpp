// Shared adaptive PPM-C + causal uniform interval COPY memory.
// Original logical PPM2 arena capacity/drop semantics preserved by
// admission flags on full forward substring counts, not a new base law.
#define CIC_ONLINE_NO_MAIN
#include "causal_interval_online.cpp"
#undef CIC_ONLINE_NO_MAIN
#include "ppm_interval_reference.hpp"
#include <memory>
struct Param {
 U D,arena,K,a,b,T;std::string wire;
 Param(U d,U cap,U k,U x,U y):D(d),arena(cap),K(k),a(x),b(y),T(checked(W(x)+y)){
  if(d>UINT32_MAX||!k||!x||cap/sizeof(PRec)<=2||cap/sizeof(PRec)>UINT32_MAX)throw std::invalid_argument("AIPC native ABI");
 }
 static U var(const std::string&s,size_t&i){
  U x=0;unsigned k=0;size_t p=i;
  for(;;){if(i>=s.size()||k>=64)throw std::runtime_error("truncated ULEB");unsigned b=uint8_t(s[i++]);if(k==63&&(b&127)>1)throw std::overflow_error("ULEB");x|=U(b&127)<<k;
   if(b<128){if(i>p+1&&b==0)throw std::runtime_error("noncanonical ULEB");return x;}k+=7;}
 }
 static Param parse(std::string s){
  if(s.compare(0,4,"AIPC"))throw std::runtime_error("AIPC");size_t p=4;U n=var(s,p);
  if(n>s.size()-p)throw std::runtime_error("embedded PPM2");std::string base=s.substr(p,n);p+=n;
  if(base.compare(0,4,"PPM2"))throw std::runtime_error("PPM2");size_t q=4;U d=var(base,q),cap=var(base,q);if(q!=base.size())throw std::runtime_error("base trailing");
  U k=var(s,p),a=var(s,p),b=var(s,p);if(p!=s.size())throw std::runtime_error("AIPC trailing");Param P(d,cap,k,a,b);P.wire=std::move(s);return P;
 }
};
enum : unsigned { CTX=1, OUT=2 };
struct SharedNode {
 U total=0;UI first=0,next=0,parent=0,count=0;uint8_t byte=0,flags=0;
};
struct Shared {
 const Param&B;U H,L,K,max_nodes,max_recent,max_replay,t=0,logical_used=2,logical_drop=0;
 bool retain,indexed,share;std::string raw,hist;std::unique_ptr<LazyPPM>separate;
 std::vector<SharedNode>N;std::vector<UI>suffix;std::deque<Frame>recent;U recent_records=0;
 U peak_nodes=0,peak_recent=0,peak_payload=0,peak_scratch=0,edge_checks=0,index_queries=0,scan_queries=0,scan_bytes=0,updates=0,drops=0,fallback_replay=0;
 double fallback_seconds=0.;
 Shared(const Param&B,U horizon,U cap,U ring,bool keep,int mode,U replay):B(B),H(horizon),L(B.K),K(B.K),max_nodes(cap),max_recent(ring),max_replay(replay),retain(keep),indexed(cap>0),share(false){
  if(!H||H>UINT32_MAX||cap>UINT32_MAX||mode<0||mode>2)throw std::invalid_argument("PPM/source horizon/layout");
  // 0 auto: share already-required COPY topology whenever it
  // contains all PPM rows. Otherwise stronger split sparse PPM.
  share=indexed&&(mode==1||(mode==0&&B.D+1<=K));if(share)L=std::max<U>(B.D+1,K);
  intervals(H,K);U q=std::min(H,K);W bound=W(q)*(W(q)*(q+1)/2+2*W(q));
  if(indexed&&W(ring)<bound){indexed=false;share=false;L=K;}
  if(!retain&&(!indexed||W(cap)<W(1)+intervals(H,L)))throw std::invalid_argument("spectrum-only full horizon admission");
  if(indexed){N.push_back(SharedNode{});N[0].flags=CTX;}
  if(!share)separate=std::make_unique<LazyPPM>(B.arena,B.D);
  stat();
 }
 U used()const{return share?logical_used:separate->used;}
 U dropped()const{return share?logical_drop:separate->dropped;}
 U payload()const{
  W z=W(raw.capacity())+hist.capacity()+W(N.capacity())*sizeof(SharedNode)+W(suffix.capacity())*sizeof(UI);
  for(auto&r:recent)z+=W(r.d.capacity())*sizeof(Delta);if(separate)z+=W(separate->r.capacity())*sizeof(PRec);return checked(z);
 }
 void stat(){peak_payload=std::max(peak_payload,payload());peak_nodes=std::max<U>(peak_nodes,N.size());peak_recent=std::max(peak_recent,recent_records);}
 UI find(UI u,unsigned c){
  for(UI v=N[u].first;v;v=N[v].next){edge_checks++;if(N[v].byte==c)return v;}return 0;
 }
 UI child(UI u,unsigned c){
  UI v=find(u,c);if(v)return v;
  if(N.size()>=max_nodes)throw std::length_error("shared node preflight");
  v=UI(N.size());SharedNode x;x.parent=u;x.byte=c;x.next=N[u].first;N.push_back(x);N[u].first=v;return v;
 }
 void abandon(){
  if(!retain)throw std::length_error("shared spectrum cap and no raw");
  if(share&&t>max_replay)throw std::length_error("explicit exact PPM fallback replay cap");
  // Reconstruct original arena law from past only, no hidden
  // inferred source or dropping old source intervals.
  if(share){
   auto a=Clock::now();auto p=std::make_unique<LazyPPM>(B.arena,B.D);
   for(U i=0;i<t;i++)p->observe(raw,i);
   if(p->used!=logical_used||p->dropped!=logical_drop)throw std::runtime_error("logical shared cap replay");
   fallback_seconds+=elapsed(a);fallback_replay+=t;separate=std::move(p);
   hist=raw.substr(t> B.D?t-B.D:0);
   stat(); // transient combined logical stores explicitly charged
  }
  std::vector<SharedNode>().swap(N);std::vector<UI>().swap(suffix);recent.clear();recent_records=0;indexed=false;share=false;L=K;drops++;stat();
 }
 void prepare(){
  if(t>=H)throw std::length_error("external frame horizon");U n=std::min(L,t+1);
  if(indexed&&W(N.size())+n>max_nodes)abandon();
 }
 void mark_out(UI v){
  if(N[v].flags&OUT)return;
  if(logical_used>=B.arena/sizeof(PRec)){logical_drop++;return;}
  // Permanent logical cap: outcome admitted at first occurrence,
  // never restores previously missed count. All future occurrences
  // reach it and source true count is exactly PPM's count.
  if(N[v].count)throw std::runtime_error("admission first occurrence invariant");
  N[v].flags|=OUT;logical_used++;
 }
 void append(unsigned c){
  prepare();U n=std::min(L,t+1),q=std::min(K,t+1);
  if(indexed){
   size_t need=N.size()+n;if(N.capacity()<need){
    peak_scratch=std::max<U>(peak_scratch,checked(W(N.capacity())*sizeof(SharedNode)));
    N.reserve(std::min<U>(max_nodes,std::max<U>(need,2*U(N.capacity()))));
   }
   std::vector<UI>S;S.reserve(n);S.push_back(child(0,c));for(U j=1;j<n;j++)S.push_back(child(suffix[j-1],c));
   if(share){
    mark_out(S[0]);for(U j=1;j<=B.D&&j<=t;j++){
     UI u=suffix[j-1];if(!(N[u].flags&CTX)){
      if(logical_used+2>B.arena/sizeof(PRec)){logical_drop++;break;}
      N[u].flags|=CTX;logical_used+=2;
     }
     mark_out(S[j]);
    }
   }
   std::vector<Delta>d;d.reserve(size_t(W(q)*(q+1)/2+2*W(q)));
   for(U j=0;j<n;j++){
    UI v=S[j];if(N[v].count==UINT32_MAX)throw std::overflow_error("true substring count");N[v].count++;
    if(j>=q)continue;
    d.push_back({v,1,0});for(UI p=v;;p=N[p].parent){N[p].total++;d.push_back({p,0,1});if(!p)break;}
   }
   std::sort(d.begin(),d.end(),[](auto&a,auto&b){return a.id<b.id;});std::vector<Delta>E;
   for(auto z:d){if(!E.empty()&&E.back().id==z.id){E.back().c+=z.c;E.back().f+=z.f;}else E.push_back(z);}
   peak_scratch=std::max<U>(peak_scratch,checked(W(d.capacity()+E.capacity())*sizeof(Delta)+W(S.capacity())*sizeof(UI)));
   suffix.swap(S);updates=checked(W(updates)+n);recent_records+=E.size();recent.push_back({t+1,std::move(E)});
   while(!recent.empty()&&recent.front().version<=t+1-std::min(K,t+1)){recent_records-=recent.front().d.size();recent.pop_front();}
   if(recent_records>max_recent||N[0].total!=intervals(t+1,K))throw std::runtime_error("copy count/ring invariant");
  }
  if(!share){size_t pos=hist.size();hist.push_back(char(c));separate->observe(hist,pos);if(hist.size()>B.D)hist.erase(0,hist.size()-B.D);}
  if(retain)raw.push_back(char(c));t++;stat();
 }
 CF old(UI v,U m){
  CF z{N[v].count,N[v].total};for(auto it=recent.rbegin();it!=recent.rend()&&it->version>m;++it){
   auto a=std::lower_bound(it->d.begin(),it->d.end(),v,[](auto&x,UI y){return x.id<y;});
   if(a!=it->d.end()&&a->id==v){if(a->c>z.count||a->f>z.total)throw std::runtime_error("old source count");z.count-=a->c;z.total-=a->f;}
  }
  if(z.count>z.total)throw std::runtime_error("copy count");return z;
 }
 CF extension(U l,unsigned c){
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_count(raw,t,l,c,K);}
  index_queries++;UI v=find(l?suffix[l-1]:0,c);return v?old(v,t-l):CF{};
 }
 std::array<CF,256> all(U l){
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_all(raw,t,l,K);}
  index_queries++;std::array<CF,256>Z{};UI u=l?suffix[l-1]:0;
  for(UI v=N[u].first;v;v=N[v].next)Z[N[v].byte]=old(v,t-l);return Z;
 }
 std::vector<UI> contexts(){
  if(!share)return separate->path(hist,hist.size(),false);
  std::vector<UI>P{0};for(U j=1;j<=B.D&&j<=t;j++){UI u=suffix[j-1];if(!(N[u].flags&CTX))break;P.push_back(u);}return P;
 }
 template<class Fn>void items(UI p,Fn&&f){
  if(share){for(UI v=N[p].first;v;v=N[v].next)if(N[v].flags&OUT)f(unsigned(N[v].byte),U(N[v].count));}
  else{auto&r=separate->r;for(UI v=r[p].count;v;v=r[v].edge)f(unsigned(r[v].total),U(r[v].count));}
 }
 struct Row {U n=0,d=0,c=0;std::array<bool,256> seen{};};
 Row count_row(UI p,const std::array<bool,256>&excluded,unsigned target){
  Row R;items(p,[&](unsigned c,U n){if(!excluded[c]){R.n+=n;R.d++;R.seen[c]=true;if(c==target)R.c=n;}});return R;
 }
 R base_prob(unsigned y){
  auto P=contexts();std::array<bool,256>E{};U available=256;R z=one();
  for(auto i=P.rbegin();i!=P.rend();++i){
   Row r=count_row(*i,E,y);if(!r.d)continue;U d=r.n+(r.d==available?0:r.d);
   if(r.c)return rat(z,r.c,d);if(r.d>=available)throw std::runtime_error("PPM escape");
   z=rat(z,r.d,r.n+r.d);available-=r.d;for(unsigned c=0;c<256;c++)E[c]=E[c]||r.seen[c];
  }
  if(!available||E[y])throw std::runtime_error("PPM fallback");return rat(z,1,available);
 }
 Q base_exact(unsigned y){
  auto P=contexts();std::array<bool,256>E{};U available=256;Big n=1,d=1;
  for(auto i=P.rbegin();i!=P.rend();++i){
   Row r=count_row(*i,E,y);if(!r.d)continue;
   if(r.c)return Q(n*r.c,d*(r.n+(r.d==available?0:r.d)));
   if(r.d>=available)throw std::runtime_error("PPM exact escape");n*=r.d;d*=r.n+r.d;available-=r.d;for(unsigned c=0;c<256;c++)E[c]=E[c]||r.seen[c];
  }
  if(!available||E[y])throw std::runtime_error("PPM exact fallback");return Q(n,d*available);
 }
 std::array<R,256> base_vec(){
  auto P=contexts();std::array<R,256>Z{};std::array<bool,256>E{};U available=256;R q=one();
  for(auto i=P.rbegin();i!=P.rend();++i){
   Row r=count_row(*i,E,256);if(!r.d)continue;U d=r.n+(r.d==available?0:r.d);
   items(*i,[&](unsigned c,U n){if(!E[c])Z[c]=rat(q,n,d);});
   if(r.d==available)return Z;q=rat(q,r.d,d);available-=r.d;for(unsigned c=0;c<256;c++)E[c]=E[c]||r.seen[c];
  }
  if(!available)throw std::runtime_error("PPM vector fallback");for(unsigned c=0;c<256;c++)if(!E[c])Z[c]=rat(q,1,available);return Z;
 }
 unsigned base_sample(std::mt19937_64&r){
  auto P=contexts();std::array<bool,256>E{};U available=256;
  for(auto i=P.rbegin();i!=P.rend();++i){
   Row z=count_row(*i,E,256);if(!z.d)continue;U v=below(r,z.n+(z.d==available?0:z.d));
   if(v<z.n){unsigned ret=256;items(*i,[&](unsigned c,U n){if(ret==256&&!E[c]){if(v<n)ret=c;else v-=n;}});if(ret>=256)throw std::runtime_error("PPM sample");return ret;}
   if(z.d>=available)throw std::runtime_error("PPM sample escape");available-=z.d;for(unsigned c=0;c<256;c++)E[c]=E[c]||z.seen[c];
  }
  if(!available)throw std::runtime_error("PPM uniform");U v=below(r,available);for(unsigned c=0;c<256;c++)if(!E[c]){if(!v)return c;v--;}
  throw std::runtime_error("uniform sample");
 }
 std::string sample_word(std::mt19937_64&r){
  if(!indexed||!t)throw std::runtime_error("copy spectrum sample");UI u=0;std::string out;
  for(;;){U c=N[u].count,v=below(r,N[u].total);if(v<c)return out;v-=c;UI s=N[u].first;
   while(s&&v>=N[s].total){v-=N[s].total;s=N[s].next;}
   if(!s)throw std::runtime_error("copy spelling sample");out.push_back(char(N[s].byte));u=s;
  }
 }
};

static U ppm_l(const Param&B,U H,U payload){
 U L=std::min(B.K,H);if((W(L)+1)*2*sizeof(R)>payload)throw std::length_error("pending payload");
 W per=W(B.D+2)*bbits(H+256)+bbits(B.T)+bbits(intervals(H,B.K))+64+8*W(L)+4*W(B.D+2);
 W limit=W(std::numeric_limits<I>::max()/4)-4096;if(W(H)>limit/per)throw std::length_error("scaled exponent horizon");return L;
}
struct PObserver {
 const Param&B;Shared S;U L;R A=one(),T=one();std::vector<R>P,Qp;U peak_active=0,queries=0;
 bool open=false;Big draw=0;unsigned draw_bits=0;
 PObserver(const Param&B,U H,U cap,U ring,bool keep,int mode,U replay,U pb):B(B),S(B,H,cap,ring,keep,mode,replay),L(ppm_l(B,H,pb)),P(L+1),Qp(L+1){}
 R literal_mass()const{return S.t&&B.b?rat(A,B.a,B.T):A;}
 R new_copy()const{return S.t&&B.b?rat(rat(A,B.b,B.T),1,intervals(S.t,B.K)):R{};}
 template<class Fn>void each(Fn&&f){
  R v=new_copy();if(v.hi.m)f(U(0),v);for(U l=1;l<L&&l<=S.t;l++)if(P[l].hi.m)f(l,P[l]);
 }
 R observe(unsigned c){
  if(c>=256||open)throw std::invalid_argument("raw observer/entropy");S.prepare();
  R l=times(literal_mass(),S.base_prob(c)),a=l,t=l;std::fill(Qp.begin(),Qp.end(),R{});U active=0;
  each([&](U i,R v){CF z=S.extension(i,c);
   if(z.count)a=plus(a,scaleR(v,z.count));if(z.total)t=plus(t,scaleR(v,z.total));
   if(z.total>z.count){if(i+1>=L)throw std::runtime_error("pending cap");Qp[i+1]=v;active++;}
  });
  R p=probRatio(t,T);A=a;T=t;P.swap(Qp);S.append(c);peak_active=std::max(peak_active,active);return p;
 }
 std::array<R,256> weights(){
  auto z=S.base_vec();R l=literal_mass();for(auto&v:z)v=times(v,l);
  each([&](U i,R v){auto C=S.all(i);for(unsigned c=0;c<256;c++)if(C[c].total)z[c]=plus(z[c],scaleR(v,C[c].total));});
  queries++;return z;
 }
 U pending_payload()const{return checked(W(P.capacity()+Qp.capacity())*sizeof(R));}
};
// Independent root-original reverse-context arena comparator.
// Exact rational byte probability, including original exclusion and
// cap/drop behavior. No full source spectrum assumed.
template<class P>static Q root_base_exact(P &M,const std::string&raw,U t,unsigned y){
 auto p=M.path(raw,t,false);std::array<bool,256>E{};U available=256;Big n=1,d=1;
 for(auto i=p.rbegin();i!=p.rend();++i){
  U N=0,D=0,C=0;for(UI k=M.r[*i].count;k;k=M.r[k].edge)if(!E[M.r[k].total]){N+=M.r[k].count;D++;if(M.r[k].total==y)C=M.r[k].count;}
  if(!D)continue;if(C)return Q(n*C,d*(N+(D==available?0:D)));if(D>=available)throw std::runtime_error("original PPM escape");
  n*=D;d*=N+D;for(UI k=M.r[*i].count;k;k=M.r[k].edge)if(!E[M.r[k].total]){E[M.r[k].total]=true;available--;}
 }
 if(!available||E[y])throw std::runtime_error("original PPM fallback");return Q(n,d*available);
}
template<class P>struct PExact {
 const Param&B;std::string raw;P base;U t=0,L;Big A=1,T=1;std::vector<Big>W0,W1;Q mass=Q(1,1);
 PExact(const Param&B,std::string_view x,U H):B(B),raw(x),base(B.arena,B.D),L(std::min(B.K,H)),W0(L+1),W1(L+1){}
 Q next(unsigned c,bool commit){
  Q q=root_base_exact(base,raw,t,c);Big D=q.d,l=A*q.n,f=0;
  if(t&&B.b){U N=intervals(t,B.K);D*=B.T;D*=N;l*=B.a;l*=N;f=A*B.b*q.d;}
  Big a=l,z=l;std::fill(W1.begin(),W1.end(),Big(0));
  auto use=[&](U i,const Big&v){CF r=direct_count(raw,t,i,c,B.K);a+=v*r.count;z+=v*r.total;
   if(r.total>r.count){if(i+1>=W1.size())throw std::runtime_error("pending cap exact");W1[i+1]=v;}
  };
  if(f!=0)use(0,f);for(U i=1;i<L&&i<=t;i++)if(W0[i]!=0)use(i,W0[i]*D);
  Q p(z,T*D);
  if(commit){
   if(t>=raw.size()||uint8_t(raw[t])!=c)throw std::runtime_error("exact replay input");
   Big g=a;for(auto&v:W1)g=bgcd(g,v);A=a/g;T=z/g;for(auto&v:W1)v/=g;W0.swap(W1);base.observe(raw,t);t++;mass=qtimes(mass,p);
  }
  return p;
 }
 void replay(){while(t<raw.size())next(uint8_t(raw[t]),true);}
 Q complete()const{return qtimes(mass,Q(A,T));}
 std::array<Q,256> cdf(){std::array<Q,256>C;Q s;for(unsigned c=0;c<256;c++){s=qplus(s,next(c,false));C[c]=s;}if(cmpQ(s,Q(1,1)))throw std::runtime_error("proper adaptive CDF");return C;}
};
static W ppm_exact_bound(const Param&B,U n){
 U d=bbits(n+256),i=bbits(intervals(n+1,B.K)),g=bbits(B.T);
 // All byte probabilities of one PPM exclusion row chain have
 // common denominator dividing product of ≤D+2 escape/terminal row
 // denominators; actual sums over symbols preserve that bound.
 W p=W(B.D+2)*d+g+i+2;return W(n+1)*p+256;
}
static Sample ppm_sample_next(PObserver&O,std::mt19937_64&r,U replay,U bits,unsigned random_cap){
 O.S.prepare();if(!O.open){if(random_cap<64)throw std::invalid_argument("random bits");O.draw=Big(r());O.draw_bits=64;O.open=true;}
 auto commit=[&](unsigned c,bool ex){O.open=false;O.observe(c);return Sample{int(c),ex,false};};
 if(O.draw_bits==64){
  U k=U(O.draw.get_ui());auto w=O.weights();std::array<R,257>pre{},suf{};
  for(int c=0;c<256;c++)pre[c+1]=plus(pre[c],w[c]);for(int c=255;c>=0;c--)suf[c]=plus(w[c],suf[c+1]);
  R lo{};for(int c=0;c<256;c++){R hi=cut(pre[c+1],suf[c+1]);if(cmpW(k,-64,lo.hi.m,lo.hi.e)>=0&&cmpW(W(k)+1,-64,hi.lo.m,hi.lo.e)<=0)return commit(c,false);lo=hi;}
 }
 if(!O.S.retain||O.S.t>replay||ppm_exact_bound(O.B,O.S.t)>bits)return {-1,false,true};
 PExact<LazyPPM>E(O.B,O.S.raw,O.S.H);E.replay();auto C=E.cdf();
 for(;;){Big d=Big(1)<<O.draw_bits;Q lo;
  for(unsigned c=0;c<256;c++){const Q&hi=C[c];if(O.draw*lo.d>=lo.n*d&&(O.draw+1)*hi.d<=hi.n*d)return commit(c,true);lo=hi;}
  if(O.draw_bits>=random_cap)return {-1,true,true};O.draw=(O.draw<<1)|(r()&1);O.draw_bits++;
 }
}
struct PLatent{
 const Param&B;Shared S;std::string pending;size_t at=0;U copies=0;
 PLatent(const Param&B,U H,U cap,U ring,bool keep,int mode,U replay):B(B),S(B,H,cap,ring,keep,mode,replay){}
 unsigned next(std::mt19937_64&r){
  S.prepare();unsigned c;
  if(at==pending.size()){pending.clear();at=0;if(S.t&&B.b&&below(r,B.T)>=B.a){
   copies++;
   if(!S.retain)pending=S.sample_word(r);
   else{U k=std::min(B.K,S.t),v=below(r,intervals(S.t,B.K)),full=checked(W(S.t-k+1)*k),i,n;
    if(v<full){i=v/k;n=v%k+1;}else{v-=full;i=S.t-k+1;for(n=k-1;v>=n;n--,i++)v-=n;n=v+1;}pending=S.raw.substr(i,n);}
  }}
  if(at<pending.size())c=uint8_t(pending[at++]);else c=S.base_sample(r);
  S.append(c);return c;
 }
};

static void shared_json(const Shared&S){
 std::cout<<"{\"share_ppm\":"<<(S.share?"true":"false")<<",\"indexed\":"<<(S.indexed?"true":"false")<<",\"raw_retained_bytes\":"<<S.raw.size()
 <<",\"ppm_logical_capacity_bytes\":"<<(S.B.arena/sizeof(PRec))*sizeof(PRec)<<",\"ppm_logical_used_records\":"<<S.used()<<",\"ppm_logical_dropped\":"<<S.dropped()
 <<",\"separate_ppm_actual_capacity_bytes\":"<<(S.separate?S.separate->r.capacity()*sizeof(PRec):0)
 <<",\"source_nodes\":"<<S.N.size()<<",\"source_peak_nodes\":"<<S.peak_nodes<<",\"recent_peak_records\":"<<S.peak_recent<<",\"named_peak_payload\":"<<S.peak_payload
 <<",\"named_scratch_peak\":"<<S.peak_scratch<<",\"edge_checks\":"<<S.edge_checks<<",\"source_index_queries\":"<<S.index_queries<<",\"source_direct_queries\":"<<S.scan_queries
 <<",\"source_direct_prefix_bytes_proxy\":"<<S.scan_bytes<<",\"index_updates\":"<<S.updates<<",\"index_drops\":"<<S.drops<<",\"fallback_replay_bytes\":"<<S.fallback_replay
 <<",\"fallback_seconds\":"<<S.fallback_seconds<<"}";
}
static U control_rows(const Param&B,const std::string&x,std::vector<PObserver*>&V,U &full){
 PExact<PPMOrig>E(B,x,x.size());U checks=0;
 for(U i=0;i<x.size();i++){
  unsigned c=uint8_t(x[i]);
  for(auto*o:V){
   if(cmpQ(o->S.base_exact(c),root_base_exact(E.base,x,i,c)))throw std::runtime_error("PPM row exact");
   if(o->S.used()!=E.base.used||o->S.dropped()!=E.base.dropped)throw std::runtime_error("PPM logical cap before-byte");
   checks++;
  }
  if(i==0||i==std::min(B.K,U(x.size()/3))||i==std::min(2*B.K,U(2*x.size()/3))){
   std::vector<std::array<R,256>>Z;for(auto*o:V)Z.push_back(o->weights());
   for(unsigned y=0;y<256;y++){
    Q p=E.next(y,false);Q q=root_base_exact(E.base,x,i,y);
    for(size_t j=0;j<V.size();j++){
     if(cmpQ(V[j]->S.base_exact(y),q)||!encloses(probRatio(Z[j][y],V[j]->T),p))throw std::runtime_error("full PPM/copy law");
     checks+=2;
    }
   }full++;
  }
  Q p=E.next(c,true);for(auto*o:V){
   R r=o->observe(c);if(!encloses(r,p)||!encloses(o->A,E.complete())||!encloses(o->T,E.mass))throw std::runtime_error("adaptive raw enclosure");
   if(o->S.used()!=E.base.used||o->S.dropped()!=E.base.dropped)throw std::runtime_error("PPM logical cap after-byte");checks+=5;
  }
 }return checks;
}
static void shared_control(const Param&B){
 auto begin=Clock::now();U K=B.K,H=checked(W(3)*K+5),L=std::min(H,K),ring=ring_bound(L),cap=checked(W(1)+intervals(H,std::max(B.D+1,K))),pb=checked((W(L)+1)*2*sizeof(R));
 if(cap>UINT32_MAX)throw std::length_error("constructed horizon");
 std::string x;for(U i=0;i<H;i++)x.push_back(char((i<2*K?i%K:i)%256));
 U checks=0,full=0;
 PObserver shared(B,H,cap,ring,false,0,H,pb),split(B,H,cap,ring,false,2,H,pb),direct(B,H,0,0,true,0,H,pb);
 std::vector<PObserver*>V{&shared,&split,&direct};checks+=control_rows(B,x,V,full);
 if(!shared.S.share||split.S.share||!shared.S.raw.empty()||!split.S.raw.empty()||shared.S.used()!=split.S.used())throw std::runtime_error("actual shared/split paths");
 // Necessary logical-cap corner controls on identical constructed
 // bytes: one spare record after first root outcome (missing context
 // needs2 and may fail before a later root outcome consumes spare),
 // and two spare records (empty admitted context when outcome fails).
 std::string q="AABAAABCABAAABAC";U h=q.size(),l=std::min(K,h),r=ring_bound(l),ncap=checked(W(1)+intervals(h,std::max(B.D+1,K))),p0=checked((W(l)+1)*2*sizeof(R));
 U tiny_checks=0,tiny_drops=0,physical_drops=0;
 for(U records:{U(4),U(5)}){
  Param p(B.D,records*sizeof(PRec),K,B.a,B.b);
  PObserver a(p,h,ncap,r,false,1,h,p0),b(p,h,checked(W(1)+intervals(4,std::max(B.D+1,K))),r,true,1,h,p0),c(p,h,ncap,r,false,2,h,p0);
  std::vector<PObserver*>X{&a,&b,&c};tiny_checks+=control_rows(p,q,X,full);tiny_drops+=a.S.dropped();physical_drops+=b.S.drops;
  if(!a.S.dropped()||!b.S.drops||a.S.used()!=b.S.used()||a.S.dropped()!=b.S.dropped())throw std::runtime_error("cap/drop path");
 }
 // Adaptive exact conditional entropy branch with same U; actual CP
 // and one earlier raw prefix, source-only constructed.
 U m=K+1;PObserver O(B,H,cap,ring,true,0,H,pb);for(U i=0;i<m;i++)O.observe(uint8_t(x[i]));
 PExact<LazyPPM>E(B,std::string_view(x.data(),m),H);E.replay();auto C=E.cdf();int c0=-1;
 for(unsigned c=0;c<255;c++){Big z=C[c].n<<64;if(z%C[c].d!=0){O.draw=z/C[c].d;O.draw_bits=64;O.open=true;c0=c;break;}}
 if(c0<0)throw std::runtime_error("adaptive non-dyadic cut");
 Big old=O.draw;U seed=B.D*131+B.K*17+B.a+B.b;std::mt19937_64 rng(seed);
 auto s=ppm_sample_next(O,rng,0,0,64);if(!s.deferred||O.draw!=old||O.S.t!=m)throw std::runtime_error("same entropy deferred");
 s=ppm_sample_next(O,rng,m,checked(ppm_exact_bound(B,m)),65+mpz_sizeinbase(C[c0].d.get_mpz_t(),2));
 if(s.deferred||!s.exact_fallback||O.S.t!=m+1)throw std::runtime_error("exact adaptive fallback");
 Q low=s.byte?C[s.byte-1]:Q{};Big d=Big(1)<<O.draw_bits;if(O.draw*low.d<low.n*d||(O.draw+1)*C[s.byte].d>C[s.byte].n*d)throw std::runtime_error("same exact adaptive bin");
 PLatent G(B,H,cap,ring,false,0,H);std::mt19937_64 rr(seed);std::string emitted;for(U i=0;i<H;i++)emitted.push_back(char(G.next(rr)));
 std::cout<<"{\"scope\":\"AIPC CP-only constructed exact shared/split/PPM-cap controls\",\"K\":"<<B.K<<",\"D\":"<<B.D<<",\"a\":"<<B.a<<",\"b\":"<<B.b<<",\"horizon\":"<<H
  <<",\"actual_exact_checks\":"<<checks<<",\"tiny_cap_checks\":"<<tiny_checks<<",\"tiny_logical_drops\":"<<tiny_drops<<",\"physical_fallbacks\":"<<physical_drops
  <<",\"full_prefix_laws\":"<<full<<",\"same_entropy_fallback\":true,\"refined_bits\":"<<O.draw_bits<<",\"free_generated_bytes\":"<<emitted.size()<<",\"free_copy_ops\":"<<G.copies
  <<",\"shared_node_size\":"<<sizeof(SharedNode)<<",\"root_ppm_record_size\":"<<sizeof(PRec)<<",\"pending_payload\":"<<shared.pending_payload()<<",\"shared\":";
 shared_json(shared.S);std::cout<<",\"split\":";shared_json(split.S);std::cout<<",\"direct\":";shared_json(direct.S);
 std::cout<<",\"seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;
}
#ifndef PPM_CIC_NO_MAIN
int main(int argc,char**argv){
 try{
 if(argc<3)throw std::invalid_argument("AIPC frozen CP and mode");
 auto begin=Clock::now();Param B=Param::parse(read(argv[1]));std::string mode=argv[2];
 if(mode=="control"&&argc==3){shared_control(B);return 0;}
 if(mode=="trace"&&argc==12){
  std::string x=read(argv[3]);U H=std::stoull(argv[4]),cap=std::stoull(argv[5]),ring=std::stoull(argv[6]),keep=std::stoull(argv[7]);int layout=std::stoi(argv[8]);U replay=std::stoull(argv[9]),en=std::stoull(argv[10]),ed=std::stoull(argv[11]);
  if(x.size()>H||keep>1)throw std::invalid_argument("observed frame");U pb=checked((W(std::min(H,B.K))+1)*2*sizeof(R));PObserver O(B,H,cap,ring,keep,layout,replay,pb);
  auto t=Clock::now();U good=0;for(unsigned char c:x)good+=rel_ok(O.observe(c),en,ed);
  std::cout<<"{\"scope\":\"one causal adaptive observed-only raw trace\",\"bytes\":"<<x.size()<<",\"within_relative_contract\":"<<good<<",\"complete_boundary_mass\":";printR(O.A);std::cout<<",\"censored_prefix_mass\":";printR(O.T);
  std::cout<<",\"trace_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"pending_payload\":"<<O.pending_payload()<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";shared_json(O.S);std::cout<<"}"<<std::endl;return 0;
 }
 if(mode=="latent"&&argc==10){
  U H=std::stoull(argv[3]),cap=std::stoull(argv[4]),ring=std::stoull(argv[5]),keep=std::stoull(argv[6]);int layout=std::stoi(argv[7]);U replay=std::stoull(argv[8]),seed=std::stoull(argv[9]);if(keep>1)throw std::invalid_argument("raw retain");
  PLatent O(B,H,cap,ring,keep,layout,replay);std::mt19937_64 r(seed);auto t=Clock::now();std::string out;out.reserve(H);for(U i=0;i<H;i++)out.push_back(char(O.next(r)));
  std::cout<<"{\"scope\":\"exact free adaptive raw generation, external frame\",\"bytes\":"<<H<<",\"output_buffer_bytes\":"<<out.capacity()<<",\"copies\":"<<O.copies<<",\"generation_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";shared_json(O.S);std::cout<<"}"<<std::endl;return 0;
 }
 if(mode=="conditional"&&argc==14){
  std::string x=read(argv[3]);U H=std::stoull(argv[4]),cap=std::stoull(argv[5]),ring=std::stoull(argv[6]),keep=std::stoull(argv[7]);int layout=std::stoi(argv[8]);U resource_replay=std::stoull(argv[9]),seed=std::stoull(argv[10]),replay=std::stoull(argv[11]),bits=std::stoull(argv[12]);unsigned rbits=std::stoul(argv[13]);
  if(x.size()>H||keep>1)throw std::invalid_argument("framed prefix");U pb=checked((W(std::min(H,B.K))+1)*2*sizeof(R));PObserver O(B,H,cap,ring,keep,layout,resource_replay,pb);std::mt19937_64 r(seed);
  auto t=Clock::now();for(unsigned char c:x)O.observe(c);double observed=elapsed(t);t=Clock::now();std::string out;out.reserve(H-x.size());U exact=0;bool deferred=false;
  while(O.S.t<H){auto s=ppm_sample_next(O,r,replay,bits,rbits);exact+=s.exact_fallback;if(s.deferred){deferred=true;break;}out.push_back(char(s.byte));}
  std::cout<<"{\"scope\":\"exact conditional adaptive raw generation or terminal CLI refusal\",\"observed_bytes\":"<<x.size()<<",\"generated_bytes\":"<<out.size()<<",\"output_buffer_bytes\":"<<out.capacity()<<",\"exact_fallbacks\":"<<exact<<",\"deferred\":"<<(deferred?"true":"false")<<",\"pending_entropy_bits\":"<<(O.open?O.draw_bits:0)<<",\"observe_seconds\":"<<observed<<",\"generation_seconds\":"<<elapsed(t)<<",\"total_seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<",\"source\":";shared_json(O.S);std::cout<<"}"<<std::endl;return deferred?2:0;
 }
 throw std::invalid_argument("explicit mode arguments");
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

#endif // PPM_CIC_NO_MAIN

