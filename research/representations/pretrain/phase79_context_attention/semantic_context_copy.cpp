// Exact context-equality weighted historical COPY. Reuse immutable SIO
// PPM and uniform CopyIndex; no new data or candidate-generation policy.
#include "semantic_shared_renewal_io.cpp"
#include <numeric>
static W cwadd(W a,W b){if(b>~W(0)-a)throw Halt("context width");return a+b;}
static W cwmul(W a,W b){if(a&&b>~W(0)/a)throw Halt("context width");return a*b;}
static U cwlog(U n){return n?63-__builtin_clzll(n):0;}
static void cwinc(U&x,U n=1){x=checked(W(x)+n);}
struct CWBankStats{U bytes=0,levels=0,maximum=0,named=0,named_peak=0;double seconds=0;};
struct CWRanks{
 const SIHandle&A;U N,K,cap;std::vector<std::vector<UI>> R;CWBankStats st;
 CWRanks(const SIHandle&a,U maxd,U memory,double sec,Clock::time_point start):A(a),N(a.raw.size()),K(a.C->K),cap(memory){
  U m=std::min(N,std::max(K,std::min(maxd,N)));
  st.bytes=N;st.maximum=m;if(!N){st.seconds=elapsed(start);return;}
  U levels=1+cwlog(std::max<U>(1,m));st.levels=levels;
  W fixed=W(levels)*sizeof(std::vector<UI>)+W(levels)*N*sizeof(UI);
  W scratch=W(2)*N*sizeof(UI)+W(std::max<U>(N,256)+2)*sizeof(U);
  if(fixed+scratch>cap||fixed+scratch>SIZE_MAX)throw Halt("context rank payload");
  st.named_peak=checked(fixed+scratch);R.resize(levels);R[0].resize(N);
  for(U i=0;i<N;i++)R[0][i]=uint8_t(A.raw[i])+1;
  std::vector<UI>sa(N),tmp(N);std::iota(sa.begin(),sa.end(),0);UI mx=256;
  U half=1;
  for(U k=1;k<levels;k++,half*=2){
   checktime(start,sec);const auto&r=R[k-1];
   auto radix=[&](U shift){
    std::vector<U>C(U(mx)+2);auto key=[&](UI x)->UI{return U(x)+shift<N?r[U(x)+shift]:0;};
    for(UI x:sa)++C[key(x)+1];for(U j=1;j<C.size();j++)C[j]+=C[j-1];
    for(UI x:sa)tmp[C[key(x)]++]=x;sa.swap(tmp);
   };
   radix(half);radix(0);auto&z=R[k];z.resize(N);UI h=0,p=0,q=0;bool first=true;
   for(UI i:sa){UI x=r[i],y=U(i)+half<N?r[U(i)+half]:0;if(first||x!=p||y!=q){++h;first=false;p=x;q=y;}z[i]=h;}
   mx=h;
  }
  W named=W(R.capacity())*sizeof(std::vector<UI>);for(auto&r:R)named+=W(r.capacity())*sizeof(UI);
  if(named>cap)throw Halt("context retained ranks");st.named=checked(named);st.seconds=elapsed(start);
 }
 U key(U p,U l)const{
  if(!l||p>N||l>N-p)throw Halt("rank substring");U k=cwlog(l),b=U(1)<<k;
  if(k>=R.size())throw Halt("rank unavailable");
  return U(R[k][p])<<32|R[k][p+l-b];
 }
 U lcp(U a,U b,U lim)const{
  if(a>N||b>N||lim>N-a||lim>N-b)throw Halt("rank lcp");
  U z=0;if(!lim)return 0;U k=1+cwlog(lim);if(k>R.size())throw Halt("rank lcp width");
  while(k){--k;U l=U(1)<<k;if(l<=lim-z&&R[k][a+z]==R[k][b+z])z+=l;}return z;
 }
};
struct CWPos{U key;UI pos;};
struct CWRun{UI end,count;};
struct CWBuild{UI pos,end,count;};
struct CWCell{U key=0;UI count=0,epoch=0;};
static U cwhash(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;x^=x>>31;return x;}
static U cwpow(U n){U p=1;while(p<n){if(p>UINT64_MAX/2)throw Halt("hash capacity");p*=2;}return p;}
struct CWMap{
 std::vector<CWCell>T;U mask;UI epoch=0;
 explicit CWMap(U n):T(size_t(cwpow(checked(W(2)*n+1)))),mask(T.size()-1){}
 void reset(){if(++epoch==0){for(auto&x:T)x.epoch=0;epoch=1;}}
 U slot(U key){
  U j=cwhash(key)&mask;
  while(T[j].epoch==epoch&&T[j].key!=key)j=(j+1)&mask;
  return j;
 }
 void add(U key){auto&x=T[slot(key)];if(x.epoch!=epoch){x.key=key;x.count=0;x.epoch=epoch;}if(x.count==UINT32_MAX)throw Halt("context donor count");++x.count;}
 U get(U key){auto&x=T[slot(key)];return x.epoch==epoch?x.count:0;}
};
struct CWIndexStats{
 U bytes=0,d=0,available=0,groups=0,pair_groups=0,sweep_groups=0,pair_visits=0,sweep_queries=0,sweep_insertions=0,
   positive_rows=0,positive_records=0,runs=0,strict_rows=0,den_positive=0,named=0,named_peak=0;
 double seconds=0;
};
struct CWIndex{
 const CWRanks&R;const SIHandle&A;const CopyIndex&C;U N,K,cap;Clock::time_point start;double sec;
 std::vector<U>D,strict,off;std::vector<CWRun>runs;CWIndexStats st;
 std::vector<CWPos>pos;std::vector<UI>nr;std::vector<CWBuild>build;W scratch=0;
 W base()const{return W(D.capacity()+strict.capacity()+off.capacity())*sizeof(U)+W(nr.capacity())*sizeof(UI)+W(pos.capacity())*sizeof(CWPos);}
 W buildbytes(U n)const{return W(n)*(sizeof(CWBuild)+sizeof(CWRun));}
 void admit(W extra=0){
  W z=base()+buildbytes(build.capacity())+scratch+extra;
  if(z>cap||z>SIZE_MAX)throw Halt("context index named payload");st.named_peak=std::max(st.named_peak,checked(z));
 }
 CWIndex(const CWRanks&r,U d,const UI*keys,U nkeys,U memory,double seconds,int mode,Clock::time_point t):
 R(r),A(r.A),C(*A.C),N(r.N),K(r.K),cap(memory),start(t),sec(seconds){
  if(mode<0||mode>2||keys&&nkeys!=N||!keys&&(!d||nkeys))throw Halt("context index ABI");
  st.bytes=N;st.d=keys?0:d;
  U a=keys?N:d<N?N-d:0;
  W init=W(2*N+1+K)*sizeof(U)+W(N)*sizeof(UI)+W(a)*sizeof(CWPos);
  if(init>cap||init>SIZE_MAX)throw Halt("context fixed payload");
  D.resize(N);strict.resize(K);off.resize(N+1);nr.resize(N);pos.reserve(a);
  if(keys){
   for(U i=0;i<N;i++){if(keys[i]!=UINT32_MAX)pos.push_back({keys[i],UI(i)});if((i&65535)==0)checktime(start,sec);}
  }else if(d<N){
   for(U i=d;i<N;i++){pos.push_back({R.key(i-d,d),UI(i)});if((i&65535)==0)checktime(start,sec);}
  }
  st.available=pos.size();admit();
  std::sort(pos.begin(),pos.end(),[](const CWPos&a,const CWPos&b){return a.key!=b.key?a.key<b.key:a.pos<b.pos;});
  for(U a=0;a<pos.size();){
   checktime(start,sec);U b=a+1;while(b<pos.size()&&pos[b].key==pos[a].key)++b;
   ++st.groups;U n=b-a;
   denom(a,b);
   if(n>1&&K){
    U maxl=std::min(K,N-pos[a+1].pos);
    W pair=W(n)*(n-1)/2*(cwlog(std::max<U>(1,K))+cwlog(n)+3);
    W sweep=W(maxl)*n*3;
    W swmem=W(cwpow(checked(W(2)*n+1)))*sizeof(CWCell)+W(n)*3*sizeof(UI);
    bool use=mode==2||(mode==0&&sweep<pair&&base()+buildbytes(build.capacity())+swmem<=cap);
    if(use){if(base()+buildbytes(build.capacity())+swmem>cap)throw Halt("forced context sweep scratch");dense(a,b,maxl);++st.sweep_groups;}
    else {sparse(a,b);++st.pair_groups;}
   }
   a=b;
  }
  // Context groups processed one at a time; per-row runs append in length order.
  // Counting scatter gives compact row CSR without sorting all records.
  std::vector<CWPos>().swap(pos);scratch=0;
  for(U i=0;i<N;i++)off[i+1]=checked(W(off[i])+nr[i]);
  if(off[N]!=build.size())throw Halt("context run count");
  admit(W(N)*sizeof(U));std::vector<U>cur(off.begin(),off.end()-1);
  runs.resize(build.size());
  for(auto&x:build)runs[cur[x.pos]++]={x.end,x.count};
  for(U i=0;i<N;i++){
   if(cur[i]!=off[i+1])throw Halt("context scatter");
   U prev=0,last=UINT64_MAX;for(U j=off[i];j<off[i+1];j++){
    auto x=runs[j];if(x.end<=prev||x.count>=last||!x.count||x.end>C.row(i))throw Halt("context run invariant");
    cwinc(st.positive_records,x.end-prev);prev=x.end;last=x.count;
   }if(prev)++st.positive_rows;
  }
  st.runs=runs.size();std::vector<CWBuild>().swap(build);std::vector<UI>().swap(nr);
  W named=W(D.capacity()+strict.capacity()+off.capacity())*sizeof(U)+W(runs.capacity())*sizeof(CWRun);
  if(named>cap)throw Halt("context retained");st.named=checked(named);st.seconds=elapsed(start);
 }
 void denom(U a,U b){
  // Prior same-context launch positions; exact truncated age sum.
  U far=a;W all=0,old=0;
  for(U j=a;j<b;j++){
   U i=pos[j].pos;
   while(far<j&&U(pos[far].pos)+K<=i){old+=pos[far].pos;++far;}
   W near_n=j-far,near_sum=all-old;
   W z=W(K)*(far-a)+W(i)*near_n;
   if(z<near_sum)throw Halt("context denominator");z-=near_sum;
   if(z>intervals(i,K))throw Halt("context normalization subset");
   D[i]=checked(z);if(z)++st.den_positive;all+=i;
  }
 }
 void emit(U i,U end,U count){
  if(!end||!count||count>UINT32_MAX||end>C.row(i)||count>C.get(i,end)||nr[i]==UINT32_MAX)throw Halt("context run");
  if(build.size()==build.capacity()){
   U need=build.size()+1,n=std::max<U>(need,build.capacity()?2*U(build.capacity()):1);
   W old=W(build.capacity())*sizeof(CWBuild);
   if(base()+scratch+buildbytes(n)+old>cap)n=need;
   if(base()+scratch+buildbytes(n)+old>cap)throw Halt("context run growth");
   st.named_peak=std::max(st.named_peak,checked(base()+scratch+buildbytes(n)+old));build.reserve(size_t(n));admit();
  }
  build.push_back({UI(i),UI(end),UI(count)});nr[i]++;
 }
 void setstrict(U i,U z){
  if(!z)return;U rem=N-i;if(!rem||rem>=K||z>C.censor[i]||strict[rem])throw Halt("context strict subset");strict[rem]=z;++st.strict_rows;
 }
 void sparse(U a,U b){
  U n=b-a;scratch=W(n)*sizeof(UI);admit();std::vector<UI>L;L.reserve(n);scratch=W(L.capacity())*sizeof(UI);admit();
  for(U j=a+1;j<b;j++){
   checktime(start,sec);U i=pos[j].pos,rem=N-i;L.clear();W cens=0;
   for(U h=a;h<j;h++){
    U p=pos[h].pos,age=i-p,lim=std::min<U>({K,age,rem});U l=R.lcp(p,i,lim);cwinc(st.pair_visits);
    if(l)L.push_back(UI(l));
    if(rem<K&&l==rem&&std::min(K,age)>rem)cens+=std::min(K,age)-rem;
    if((h&65535)==0)checktime(start,sec);
   }
   std::sort(L.begin(),L.end());U left=L.size();
   for(U x=0;x<L.size();){U y=x+1;while(y<L.size()&&L[y]==L[x])++y;emit(i,L[x],left);left-=y-x;x=y;}
   setstrict(i,checked(cens));
  }scratch=0;
 }
 void dense(U a,U b,U maxl){
  U n=b-a;CWMap M(n);std::vector<UI>last(n),act,next;act.reserve(n);next.reserve(n);
  scratch=W(M.T.capacity())*sizeof(CWCell)+W(last.capacity()+act.capacity()+next.capacity())*sizeof(UI);admit();
  for(U j=1;j<n;j++)act.push_back(UI(j));
  for(U l=1;l<=maxl&&!act.empty();l++){
   checktime(start,sec);M.reset();next.clear();U j=0;
   for(UI k:act){
    U i=pos[a+k].pos,rem=N-i;
    if(l>rem){if(last[k])emit(i,l-1,last[k]);continue;}
    while(j<n&&U(pos[a+j].pos)+l<=i){M.add(R.key(pos[a+j].pos,l));++j;cwinc(st.sweep_insertions);}
    U key=R.key(i,l),c=M.get(key);cwinc(st.sweep_queries);
    if(l>1&&c>last[k]||c>C.get(i,l))throw Halt("context sweep monotone/support");
    if(last[k]&&c!=last[k])emit(i,l-1,last[k]);
    last[k]=UI(c);
    if(!c)continue;
    if(l==rem&&l<K){
     W z=W(K-l)*c;
     // Only same-context near donors can reduce strict length count.
     U lo=i>=K?i-K+1:0;
     auto it=std::lower_bound(pos.begin()+a,pos.begin()+a+k,lo,[](const CWPos&p,U x){return p.pos<x;});
     for(;it!=pos.begin()+a+k&&U(it->pos)+l<=i;++it)if(R.key(it->pos,l)==key){
      U h=i-it->pos;if(h>=K||z<K-h)throw Halt("context strict correction");z-=K-h;
     }setstrict(i,checked(z));
    }
    if(l==rem||l==maxl||l==K)emit(i,l,c);
    else next.push_back(k);
    if((k&65535)==0)checktime(start,sec);
   }
   act.swap(next);
  }scratch=0;
 }
 U get(U i,U l)const{
  if(!l||i>=N)return 0;auto a=runs.begin()+off[i],b=runs.begin()+off[i+1];
  auto it=std::lower_bound(a,b,l,[](const CWRun&r,U x){return r.end<x;});return it==b?0:it->count;
 }
 U tail(U i)const{U r=N-i;return r<K?strict[r]:0;}
};
extern "C" void* sio_context_ranks(void*h,U maxd,U memory,double seconds,CWBankStats*out,int*rc)noexcept{
 try{if(!h||!out||!rc)return nullptr;*rc=2;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);auto p=std::make_unique<CWRanks>(A,maxd,memory,seconds,t);*out=p->st;*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_context_ranks_free(void*h)noexcept{delete static_cast<CWRanks*>(h);}
extern "C" void* sio_context_index(void*h,U d,const UI*keys,U nkeys,U memory,double seconds,int mode,CWIndexStats*out,int*rc)noexcept{
 try{if(!h||!out||!rc)return nullptr;*rc=2;auto t=Clock::now();auto&R=*static_cast<CWRanks*>(h);auto p=std::make_unique<CWIndex>(R,d,keys,nkeys,memory,seconds,mode,t);*out=p->st;*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_context_index_free(void*h)noexcept{delete static_cast<CWIndex*>(h);}
extern "C" int sio_context_row(void*h,U i,U l,U*out)noexcept{
 try{auto&x=*static_cast<CWIndex*>(h);if(!out||i>=x.N)return 1;out[0]=x.D[i];out[1]=x.get(i,l);out[2]=x.tail(i);return 0;}catch(...){return 2;}
}

struct CWOffer{U u,a,b;I fee;};
struct CWBatchStats{U candidates=0,positions=0,uniform_records=0,context_runs=0,pair_runs=0,products=0,propagations=0,wide_ratios=0,named=0;double seconds=0;};
static R cwratio(W n,W d,U&wide){
 if(!d||n>d)throw Halt("weighted donor probability");
 if(!n)return {};
 if(d<=UINT64_MAX)return pm(rt(one(),U(n),U(d)));
 cwinc(wide);R a{norm(n,0,false),norm(n,0,true)},b{norm(d,0,false),norm(d,0,true)};
 return pm(divideR(a,b));
}
static W cwweighted(U x,U y,U u){return cwadd(W(x),cwmul(y,u));}
template<class F>static void cwpairs(const CWIndex&X,U i,F f){
 const auto&C=X.C;U n=C.row(i),k=X.off[i],end=X.off[i+1];
 U a=0,r0=1;
 for(U l=1;l<=n;){
  if(l>=r0){a=C.get(i,l);r0=l+1;if(!a)throw Halt("uniform COPY extent");while(r0<=n&&C.get(i,r0)==a)++r0;}
  while(k<end&&X.runs[k].end<l)++k;
  U b=k<end?X.runs[k].count:0,r=r0;
  if(k<end)r=std::min<U>(r,U(X.runs[k].end)+1);
  f(l,r-l,a,b);l=r;
 }
}
static CWBatchStats cwscore(const CWIndex&X,const CWOffer*offer,U B,U memory,double sec,Clock::time_point t,SIOScore*out){
 const auto&A=X.A;U N=X.N,K=X.K,P=std::max<U>(1,K)+1;
 if(!B||!offer||!out)throw Halt("candidate menu");
 W named=W(sizeof(R))*(W(P)*B+6*W(B))+W(B)*(sizeof(CWOffer)+sizeof(W));
 if(named>memory||named>SIZE_MAX)throw Halt("context score named payload");
 std::vector<R>F(size_t(W(P)*B)),tail(B),mass(B),work(B),lit(B),copy(B);std::vector<W>den(B);
 for(U k=0;k<B;k++){
  auto q=offer[k];if(!q.a||W(q.a)+q.b>UINT64_MAX)throw Halt("candidate old gate");
  U T=q.a+q.b;lit[k]=rt(one(),q.a,T);copy[k]=rt(one(),q.b,T);F[k]=one();
 }
 CWBatchStats st;st.candidates=B;st.named=checked(named);st.context_runs=X.runs.size();U terms=0;
 auto add=[&](R*dst,const R*src){for(U k=0;k<B;k++)if(src[k].hi.m){dst[k]=ap(dst[k],src[k]);cwinc(st.propagations);}};
 for(U i=0;i<N;i++){
  checktime(t,sec);R*cur=&F[size_t((i%P)*B)];U d0=intervals(i,K),dd=X.D[i];
  R byte=pm(divideR(one(),A.inv[i]));
  for(U k=0;k<B;k++){
   mass[k]=cur[k];cur[k]={};den[k]=cwweighted(d0,dd,offer[k].u);
   R p=i?mp(byte,lit[k]):byte;work[k]=mp(mass[k],p);cwinc(st.products);
  }
  add(&F[size_t(((i+1)%P)*B)],work.data());
  auto weight=[&](U a,U b){
   for(U k=0;k<B;k++){
    if(!offer[k].b||!i||!mass[k].hi.m){work[k]={};continue;}
    W z=cwweighted(a,b,offer[k].u);
    work[k]=mp(mass[k],mp(copy[k],cwratio(z,den[k],st.wide_ratios)));cwinc(st.products);
   }
  };
  cwpairs(X,i,[&](U l,U len,U a,U b){
   weight(a,b);cwinc(st.pair_runs);cwinc(st.uniform_records,len);cwinc(terms,len);
   for(U j=l;j<l+len;j++){add(&F[size_t(((i+j)%P)*B)],work.data());if((j&4095)==0)checktime(t,sec);}
  });
  if(X.C.censor[i]){weight(X.C.censor[i],X.tail(i));add(tail.data(),work.data());cwinc(terms);}
  cwinc(st.positions);
 }
 for(U k=0;k<B;k++){
  R c=mp(F[size_t((N%P)*B+k)],A.plan.base_inverse),s=mp(tail[k],A.plan.base_inverse),r=ap(c,s),p=feeR(divideR(r,A.baseline.raw),offer[k].fee);
  out[k]={r,p,c,s,sign(p),0,offer[k].b?terms:0,checked(W(P)*sizeof(R)),elapsed(t)};
 }
 st.seconds=elapsed(t);return st;
}
struct CWUpper{S raw_upper{},relative_paid_upper{};U pair_runs=0,terms=0,wide_ratios=0,named=0;double seconds=0;};
static CWUpper cwupper(const CWIndex&X,U lo,U hi,bool infinite,U ga,U gb,I fee,U memory,double sec,Clock::time_point t){
 const auto&A=X.A;U N=X.N,K=X.K,P=std::max<U>(1,K)+1;
 if(!ga||W(ga)+gb>UINT64_MAX||!infinite&&hi<lo)throw Halt("context envelope");
 W named=W(P)*sizeof(S);if(named>memory||named>SIZE_MAX)throw Halt("context upper named");
 std::vector<S>F(P);F[0]=integer(1);S tail{};U T=ga+gb;CWUpper st;st.named=checked(named);
 S lit=rt(one(),ga,T).hi,copy=rt(one(),gb,T).hi;
 for(U i=0;i<N;i++){
  checktime(t,sec);S z=F[i%P];F[i%P]={};U d0=intervals(i,K),dd=X.D[i];
  S B=pm(divideR(one(),A.inv[i])).hi;
  F[(i+1)%P]=au(F[(i+1)%P],mu(z,i?mu(B,lit):B));
  if(!gb||!i||!z.m)continue;
  auto weight=[&](U a,U b){
   // Exact derivative sign, no FP and no assumed proper upper law.
   // q(u) monotone on u>=0 even if d_d=0 (then m_d=0).
   bool increasing=W(b)*d0>W(a)*dd;R p{};
   if(increasing&&infinite){
    if(!dd)throw Halt("infinite denominator");p=cwratio(b,dd,st.wide_ratios);
   }else{
    U u=increasing?hi:lo;p=cwratio(cwweighted(a,b,u),cwweighted(d0,dd,u),st.wide_ratios);
   }
   return mu(mu(z,copy),p.hi);
  };
  cwpairs(X,i,[&](U l,U len,U a,U b){
   S w=weight(a,b);++st.pair_runs;cwinc(st.terms,len);
   for(U j=l;j<l+len;j++){F[(i+j)%P]=au(F[(i+j)%P],w);if((j&4095)==0)checktime(t,sec);}
  });
  if(X.C.censor[i]){tail=au(tail,weight(X.C.censor[i],X.tail(i)));cwinc(st.terms);}
 }
 st.raw_upper=mu(au(F[N%P],tail),A.plan.base_inverse.hi);
 st.relative_paid_upper=feeS(ds(st.raw_upper,A.baseline.raw.lo,true),fee);st.seconds=elapsed(t);return st;
}
extern "C" int sio_context_score(void*h,const CWOffer*offer,U B,U memory,double seconds,SIOScore*out,CWBatchStats*stats)noexcept{
 try{if(!h||!out||!stats)return 1;auto t=Clock::now();*stats=cwscore(*static_cast<CWIndex*>(h),offer,B,memory,seconds,t,out);return 0;}catch(...){return 2;}
}
extern "C" int sio_context_upper(void*h,U lo,U hi,int infinite,U ga,U gb,I fee,U memory,double seconds,CWUpper*out)noexcept{
 try{if(!h||!out||infinite<0||infinite>1)return 1;auto t=Clock::now();*out=cwupper(*static_cast<CWIndex*>(h),lo,hi,infinite,ga,gb,fee,memory,seconds,t);return 0;}catch(...){return 2;}
}
