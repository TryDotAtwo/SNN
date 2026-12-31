// Shared PPM+CIC+semantic renewal scorer: NSL1 sparse causal launches.
// Same original COPY/literal branch, NOT nested marginal PPM+CIC.
// Exact truncated suffix-rank/LCP causal matching, directed intervals.
#define main causal_interval_copy_offline_main
#include "causal_interval_copy.cpp"
#undef main
#include "ppm_interval_reference.hpp"
#include <tuple>
#include <numeric>
#include <map>
#include <set>
#include <sys/resource.h>
using UI=uint32_t;
static constexpr I ELIM=I(1)<<60;
struct Halt:std::runtime_error{using std::runtime_error::runtime_error;};
static void checktime(Clock::time_point t,double sec){if(sec>=0&&elapsed(t)>=sec)throw Halt("deadline");}
static U checked(W x){if(x>UINT64_MAX)throw Halt("named resource width");return U(x);}
static int scmp(S a,S b){
 if(!a.m||!b.m)return a.m?1:b.m?-1:0;
 if(a.e!=b.e)return a.e>b.e?1:-1;
 return a.m>b.m?1:a.m<b.m?-1:0;
}
static S ss(S a){
 if((!a.m&&a.e)||(a.m&&a.m<(U(1)<<63))||a.e<-ELIM||a.e>ELIM)throw Halt("normalized interval/exponent resource");
 return a;
}
static R rr(R a){ss(a.lo);ss(a.hi);if(scmp(a.lo,a.hi)>0)throw Halt("interval endpoints");return a;}
static R pm(R a){a=rr(a);if(scmp(a.lo,integer(1))>0)throw Halt("probability lower");if(scmp(a.hi,integer(1))>0)a.hi=integer(1);return a;}
static R ap(R a,R b){return rr(plus(a,b));}
static R mp(R a,R b){return rr(times(a,b));}
static R rt(R a,U n,U d){return rr(rat(a,n,d));}
static S au(S a,S b){return ss(add(a,b,true));}
static S mu(S a,S b){return ss(mul(a,b,true));}
static S ru(S a,U n,U d){return ss(ratio(a,n,d,true));}
static S ds(S a,S b,bool up){
 if(!b.m)throw Halt("positive denominator");if(!a.m)return {};
 W z=W(a.m)<<64,q=z/b.m;if(up&&z%b.m)++q;
 return ss(norm(q,a.e-b.e-64,up));
}
static R divideR(R a,R b){if(!b.lo.m)throw Halt("positive baseline ratio");return rr({ds(a.lo,b.hi,false),ds(a.hi,b.lo,true)});}
static S feeS(S a,I fee){
 if(!a.m)return {};__int128 e=__int128(a.e)-__int128(8)*fee;if(e<-ELIM||e>ELIM)throw Halt("fee exponent");a.e=I(e);return a;
}
static R feeR(R a,I fee){return {feeS(a.lo,fee),feeS(a.hi,fee)};}
static int sign(R a){S u=integer(1);return scmp(a.lo,u)>0?1:scmp(a.hi,u)<0?-1:scmp(a.lo,u)==0&&scmp(a.hi,u)==0?0:2;}
static U le(const std::string&b,size_t &p,unsigned n){
 if(n>8||p>b.size()||n>b.size()-p)throw Halt("NSL1 truncated");U z=0;for(unsigned i=0;i<n;i++)z|=U(uint8_t(b[p++]))<<(8*i);return z;
}
static I signed_le(U x){I z;std::memcpy(&z,&x,8);return z;}
struct Term{UI l;bool censor;R p;};
struct Launch{UI pos;std::vector<Term>T;};
struct Head{
 std::vector<Launch> A;U maxspan=1,terms=0;
 Head()=default;
 explicit Head(const std::string&b,U n){
  if(b.size()<12||b.compare(0,4,"NSL1"))throw Halt("NSL1 magic");size_t p=4;U k=le(b,p,8);if(k>n)throw Halt("active count");
  for(U j=0;j<k;j++){
   U i=le(b,p,8),m=le(b,p,4);if(i>=n||j&&i<=A.back().pos||m>(b.size()-p)/37)throw Halt("ordered active site");
   Launch z{UI(i),{}};std::pair<U,U> prev{0,0};
   for(U h=0;h<m;h++){
    U l=le(b,p,4),c=le(b,p,1);if(!l||l>n-i||c>1||c&&l!=n-i||h&&std::make_pair(l,c)<=prev)throw Halt("distinct sorted consumed length/censor");
    prev={l,c};S a{le(b,p,8),signed_le(le(b,p,8))},v{le(b,p,8),signed_le(le(b,p,8))};
    z.T.push_back({UI(l),bool(c),pm({a,v})});maxspan=std::max(maxspan,l);++terms;
   }A.push_back(std::move(z));
  }if(p!=b.size())throw Halt("NSL1 trailing");
 }
};
struct CopyIndex{
 U n=0,K=0,nz=0,rank_levels=0,named_peak=0;bool dense_route=false;
 std::vector<U> off,censor;std::vector<UI> counts;
 double seconds=0;
 explicit CopyIndex(const std::string&raw,U K_,U memory,Clock::time_point start,double sec){
  auto t=Clock::now();n=raw.size();if(n>=UINT32_MAX||!K_)throw Halt("COPY word ABI");K=std::min(K_,n);off.resize(n+1);censor.assign(n,0);if(!n)return;
  // Exact substring ranks for powers of two, sentinel rank0 after EOS.
  // Two stable integer counting sorts per doubling. No hash collisions.
  U levels=1;for(U q=1;q<K;q*=2)++levels;
  W base=W(n)*4*(levels+7)+W(n+1)*8+W(n)*8;if(base>memory)throw Halt("COPY rank named payload");
  std::vector<std::vector<UI>> ranks;std::vector<UI> sa(n),tmp(n);std::iota(sa.begin(),sa.end(),0);
  ranks.push_back(std::vector<UI>(n));for(U i=0;i<n;i++)ranks[0][i]=uint8_t(raw[i])+1;
  UI Rmax=256;U L=1;
  auto radix=[&](const std::vector<UI>&r,U shift,UI mx){
   std::vector<U>C(U(mx)+2);auto key=[&](UI i)->UI{return U(i)+shift<n?r[U(i)+shift]:0;};
   for(auto i:sa)++C[key(i)+1];for(U j=1;j<C.size();j++)C[j]+=C[j-1];
   for(auto i:sa)tmp[C[key(i)]++]=i;sa.swap(tmp);
  };
  radix(ranks.back(),0,Rmax);
  while(L<K){
   checktime(start,sec);auto&r=ranks.back();radix(r,L,Rmax);radix(r,0,Rmax);
   std::vector<UI>q(n);UI z=0,p0=0,p1=0;bool first=true;
   for(UI i:sa){UI a=r[i],b=U(i)+L<n?r[U(i)+L]:0;if(first||a!=p0||b!=p1){++z;first=false;p0=a;p1=b;}q[i]=z;}
   ranks.push_back(std::move(q));Rmax=z;L*=2;
  }rank_levels=ranks.size();
  std::vector<UI> lcp(n),grp(n),cnt(n),mxlen(n);
  for(U j=1;j<n;j++){
   checktime(start,sec);U a=sa[j-1],b=sa[j],m=0;
   for(I k=I(ranks.size())-1;k>=0;k--){U v=U(1)<<k;
    if(v<=K-m&&a+m+v<=n&&b+m+v<=n&&ranks[k][a+m]==ranks[k][b+m])m+=v;
   }lcp[j]=UI(m);
  }
  // Named array ledger: rank levels + SA/tmp + LCP/group/count/maxlen +
  // offsets/censor, and optional dense staging+compact counts. Counts
  // positive lengths contiguous for each launch. Caller other state/RSS
  // charged outside. No repeated full old string-hash index.
  if(ranks.size()!=levels)throw Halt("substring rank levels"); // conservative arrays
  W dense=W(n)*K*4;
  if(base>memory)throw Halt("COPY rank named payload");
  dense_route=base+2*dense<=memory;std::vector<UI>M;
  if(dense_route)M.resize(size_t(W(n)*K));
  named_peak=checked(base+(dense_route?dense:0));
  auto sweep=[&](bool first){
   for(U l=1;l<=K;l++){
    checktime(start,sec);UI z=0;grp[sa[0]]=0;
    for(U j=1;j<n;j++){if(lcp[j]<l)++z;grp[sa[j]]=z;}
    std::fill(cnt.begin(),cnt.begin()+U(z)+1,UI(0));
    for(U i=0;i+l<=n;i++){
     if(i>=l)++cnt[grp[i-l]];
     UI m=cnt[grp[i]];
     if(first){
      if(m){if(mxlen[i]!=l-1)throw Halt("positive prefix support");mxlen[i]=UI(l);++nz;}
      if(dense_route)M[(l-1)*n+i]=m;
      // strict final prefix with remaining r=l<K: every matching
      // source start contributes min(K,i-p)-l longer source intervals.
      if(i+l==n&&l<K&&i&&m){
       W v=W(K-l)*m;U a=i>=K?i-K+1:0,b=i>=l?i-l:0;
       if(i>=l)for(U p=a;p<=b;p++)if(grp[p]==grp[i]){
        U d=K-(i-p);if(v<d)throw Halt("strict censor count");v-=d;
       }censor[i]=checked(v);
      }
     }else if(m){if(l>mxlen[i])throw Halt("COPY transpose");counts[off[i]+l-1]=m;}
    }
   }
  };
  sweep(true);
  for(U i=0;i<n;i++)off[i+1]=off[i]+mxlen[i];if(off[n]!=nz)throw Halt("sparse COPY count");
  if(base+W(nz)*4+(dense_route?dense:0)>memory)throw Halt("COPY compact payload");
  counts.resize(nz);named_peak=std::max(named_peak,checked(base+W(nz)*4+(dense_route?dense:0)));
  if(dense_route){for(U i=0;i<n;i++)for(U l=1;l<=mxlen[i];l++)counts[off[i]+l-1]=M[(l-1)*n+i];}
  else sweep(false);
  seconds=elapsed(t);
 }
 U row(U i)const{return off[i+1]-off[i];}
 UI get(U i,U l)const{return l&&l<=row(i)?counts[off[i]+l-1]:0;}
};
struct Run{R raw{},complete{},tail{};double sec=0;U terms=0,ring=0;};
struct Combined{
 const std::string&raw;const std::vector<R>&inv;const CopyIndex&C;const Head&H;U a,b,T,N,P;
 Combined(const std::string&r,const std::vector<R>&i,const CopyIndex&c,const Head&h,U a_,U b_):raw(r),inv(i),C(c),H(h),a(a_),b(b_),N(r.size()){
  if(!a||W(a)+b>UINT64_MAX)throw Halt("original gate");T=a+b;P=std::max<U>({1,C.K,H.maxspan})+1;
 }
 Run score(U ga,U gb,Clock::time_point start,double sec)const{
  auto t=Clock::now();if(!ga&&!gb||W(ga)+gb>UINT64_MAX)throw Halt("semantic gate");U G=ga+gb;
  std::vector<R>F(P);F[0]=one();R tail{};U j=0,ops=0;
  for(U i=0;i<N;i++){
   checktime(start,sec);R z=F[i%P];F[i%P]={};const Launch*S=nullptr;
   if(j<H.A.size()&&H.A[j].pos==i)S=&H.A[j++];
   R old=S&&gb?rt(z,ga,G):z,sem=S&&gb?rt(z,gb,G):R{};
   F[(i+1)%P]=ap(F[(i+1)%P],i?rt(old,a,T):old);
   U len=b?C.row(i):0,rem=N-i;U mx=len;if(b&&C.censor[i])mx=std::max(mx,rem);
   if(S&&gb&&!S->T.empty())mx=std::max<U>(mx,S->T.back().l);
   R v=one(),copy=i&&b?rt(old,b,T):R{};U d0=i?intervals(i,C.K):0,h=0;
   for(U l=1;l<=mx;l++){
    v=mp(v,inv[i+l-1]);
    if(l<=len){R w=mp(rt(copy,C.get(i,l),d0),v);F[(i+l)%P]=ap(F[(i+l)%P],w);++ops;}
    if(S&&gb)while(h<S->T.size()&&S->T[h].l==l){
     auto&e=S->T[h++];R w=mp(mp(sem,e.p),v);if(e.censor)tail=ap(tail,w);else F[(i+l)%P]=ap(F[(i+l)%P],w);++ops;
    }
    if(b&&l==rem&&C.censor[i]){tail=ap(tail,mp(rt(copy,C.censor[i],d0),v));++ops;}
   }
  }
  Run r;r.complete=F[N%P];r.tail=tail;r.raw=ap(r.complete,tail);r.sec=elapsed(t);r.terms=ops;r.ring=P*sizeof(R);return r;
 }
 S oracle(Clock::time_point start,double sec,bool arbitrary=true,U ga=1,U gb=0)const{
  U G=ga+gb;if(!arbitrary&&(!G||G<ga))throw Halt("oracle gate");std::vector<S>F(P);F[N%P]=integer(1);U j=H.A.size();
  for(U i=N;i>0;){
   --i;checktime(start,sec);const Launch*S0=nullptr;if(j&&H.A[j-1].pos==i)S0=&H.A[--j];
   S old=i?ru(F[(i+1)%P],a,T):F[(i+1)%P],best{},v=integer(1);
   U len=b?C.row(i):0,rem=N-i,mx=len;if(b&&C.censor[i])mx=std::max(mx,rem);
   if(S0&&!S0->T.empty())mx=std::max<U>(mx,S0->T.back().l);
   U d0=i?intervals(i,C.K):0,h=0;
   for(U l=1;l<=mx;l++){
    v=mu(v,inv[i+l-1].hi);
    if(l<=len){S w=ru(ru(mu(v,F[(i+l)%P]),C.get(i,l),d0),b,T);old=au(old,w);}
    if(b&&l==rem&&C.censor[i])old=au(old,ru(ru(v,C.censor[i],d0),b,T));
    if(S0)while(h<S0->T.size()&&S0->T[h].l==l){
     auto&e=S0->T[h++];S q=mu(v,e.censor?integer(1):F[(i+l)%P]);if(scmp(q,best)>0)best=q;
    }
   }
   // Observed complete/censored events are disjoint full-word events.
   // Conditional matching mass <=1, so max event upper is universal
   // for proper semantic emitters on fixed offered support.
   F[i%P]=!S0?old:arbitrary?(scmp(old,best)>=0?old:best):au(ru(old,ga,G),ru(best,gb,G));
  }return F[0];
 }
};
static void outS(S s){std::cout<<"["<<s.m<<","<<s.e<<"]";}
static void outR(R r){std::cout<<"[";outS(r.lo);std::cout<<",";outS(r.hi);std::cout<<"]";}
static U rss(){rusage r{};getrusage(RUSAGE_SELF,&r);return r.ru_maxrss;}
static std::pair<U,U> gate(const std::string&s){auto p=s.find(':');if(p==std::string::npos)throw Halt("a:b gate");return {std::stoull(s.substr(0,p)),std::stoull(s.substr(p+1))};}
static Head support_union(const std::vector<Head>&H){
 std::map<UI,std::set<std::pair<UI,bool>>> S0;
 for(const auto&v:H)for(const auto&r:v.A){auto&T=S0[r.pos];for(const auto&q:r.T)T.insert({q.l,q.censor});}
 Head z;for(auto&v:S0){Launch r{v.first,{}};for(auto q:v.second){r.T.push_back({q.first,q.second,one()});++z.terms;z.maxspan=std::max<U>(z.maxspan,q.first);}z.A.push_back(std::move(r));}return z;
}
int main(int argc,char**argv){
 auto start=Clock::now();
 try{
  if(argc<13)throw Halt("raw depth arena K copy_a copy_b seconds named_copy_memory oracle_min_fee head.nsl fee_bytes [...] --gates [semantic a:b ...]");
  auto t=Clock::now();std::string raw=read(argv[1]);U n=raw.size(),depth=std::stoull(argv[2]),cap=std::stoull(argv[3]),K=std::stoull(argv[4]),a=std::stoull(argv[5]),b=std::stoull(argv[6]);
  double sec=std::stod(argv[7]);U mem=std::stoull(argv[8]);I oracle_fee=std::stoll(argv[9]);if(n>=UINT32_MAX||depth>UINT32_MAX)throw Halt("raw PPM ABI");
  std::vector<Head>Heads;std::vector<I>fees;int at=10;
  while(at<argc&&std::string(argv[at])!="--gates"){
   if(at+1>=argc)throw Halt("head fee pair");Heads.emplace_back(read(argv[at]),n);fees.push_back(std::stoll(argv[at+1]));at+=2;
  }if(Heads.empty()||at>=argc)throw Halt("heads --gates");++at;
  for(auto f:fees)if(oracle_fee>f)throw Halt("declared oracle minimum fee > offered actual fee");
  Head H=support_union(Heads);std::vector<R>inv(n);U used=0,dropped=0,ppmcap=0;R base_inv=one();
  {LazyPPM P(cap,UI(depth));for(U i=0;i<n;i++){checktime(start,sec);inv[i]=rr(P.inverse(P.path(raw,i,false),uint8_t(raw[i])));base_inv=mp(base_inv,inv[i]);P.observe(raw,i);}
   used=P.used;dropped=P.dropped;ppmcap=P.r.capacity()*sizeof(PRec);}
  double ppm_sec=elapsed(t);std::cout<<"{\"kind\":\"ppm\",\"bytes\":"<<n<<",\"active_union\":"<<H.A.size()<<",\"semantic_terms_union\":"<<H.terms<<",\"heads\":"<<Heads.size()<<",\"ppm_used_records\":"<<used<<",\"ppm_dropped\":"<<dropped<<",\"ppm_actual_capacity\":"<<ppmcap<<",\"base_inverse\":";outR(base_inv);std::cout<<",\"seconds\":"<<ppm_sec<<"}"<<std::endl;
  CopyIndex C(raw,K,mem,start,sec);std::cout<<"{\"kind\":\"copy_index\",\"K\":"<<C.K<<",\"positive_events\":"<<C.nz<<",\"rank_levels\":"<<C.rank_levels<<",\"dense_stage\":"<<C.dense_route<<",\"named_peak\":"<<C.named_peak<<",\"seconds\":"<<C.seconds<<"}"<<std::endl;
  Combined V(raw,inv,C,H,a,b);Run base=V.score(1,0,start,sec);
  std::cout<<"{\"kind\":\"baseline\",\"ratio\":";outR(base.raw);std::cout<<",\"complete\":";outR(base.complete);std::cout<<",\"censor\":";outR(base.tail);std::cout<<",\"terms\":"<<base.terms<<",\"seconds\":"<<base.sec<<"}"<<std::endl;
  t=Clock::now();S up=V.oracle(start,sec);S paid=feeS(ds(up,base.raw.lo,true),oracle_fee);bool excluded=scmp(paid,integer(1))<=0;
  std::cout<<"{\"kind\":\"arbitrary_gate_oracle\",\"raw_upper\":";outS(up);std::cout<<",\"relative_paid_upper\":";outS(paid);std::cout<<",\"excluded\":"<<excluded<<",\"fee_bytes\":"<<oracle_fee<<",\"seconds\":"<<elapsed(t)<<"}"<<std::endl;
  U completed=0;
  if(!excluded)for(int k=at;k<argc;k++){
   auto [ga,gb]=gate(argv[k]);
   for(U i=0;i<Heads.size();i++){
    Combined X(raw,inv,C,Heads[i],a,b);Run z=X.score(ga,gb,start,sec);R rel=feeR(divideR(z.raw,base.raw),fees[i]);
    std::cout<<"{\"kind\":\"candidate\",\"head\":"<<i<<",\"fee_bytes\":"<<fees[i]<<",\"a\":"<<ga<<",\"b\":"<<gb<<",\"raw_ratio\":";outR(z.raw);std::cout<<",\"relative_paid\":";outR(rel);std::cout<<",\"sign\":"<<sign(rel)<<",\"terms\":"<<z.terms<<",\"seconds\":"<<z.sec<<"}"<<std::endl;++completed;
   }
  }
  std::cout<<"{\"kind\":\"final\",\"status\":\"complete\",\"oracle_excluded\":"<<excluded<<",\"completed_candidates\":"<<completed<<",\"total_seconds\":"<<elapsed(start)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;return 0;
 }catch(const std::exception&e){std::cout<<"{\"kind\":\"final\",\"status\":\"unresolved\",\"total_seconds\":"<<elapsed(start)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;std::cerr<<e.what()<<std::endl;return 2;}
}

