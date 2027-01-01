// Source-only induced persistent byte-state training.
// Exact same old R32 targets; grammar is a training proposal accelerator.
// No raw file access, no hidden labels or runtime grammar parse.
#include "dgr_online.cpp"
#include <cmath>
#include <numeric>
namespace source_grammar_native {
using frozen_context::QI;
using frozen_context::timecheck;
static constexpr uint32_t NIL=UINT32_MAX;
struct Word{U lo=0;I hi=0;};
static Word word(QI x){W z=W(x);U h=U(z>>64);I k;std::memcpy(&k,&h,8);return {U(z),k};}
struct PrepStats{
 U n=0,docs=0,nodes=0,profiles=0,postings=0,peak_named=0,work=0,reason=0;
 double seconds=0,build_seconds=0,profile_seconds=0,forecast=0;
};
struct NativeStats{Word lo{},hi{};U events=0,docs=0,terms=0,reason=0,witnesses=0;double seconds=0;};
struct Node{uint32_t l,r;U len;};
static_assert(sizeof(Node)==16&&sizeof(Word)==16&&sizeof(R)==32&&sizeof(PrepStats)==96&&sizeof(NativeStats)==80);
static U pow2(W n){
 U z=1;while(W(z)<n){if(z>UINT64_MAX/2)throw std::length_error("hash extent");z*=2;}return z;
}
static W prep_bound(U n,U nd){
 // Binary grammar: ≤ n+256 nodes, n pair insertions, <2n occurrences.
 // Packed pair hash, roots; then count,potential,offset,cursor,priority,
 // positions. Hash and postings temporaries do not coexist.
 W g=W(n)+256,h=pow2(std::max<W>(2,W(2)*n));
 W build=g*sizeof(Node)+h*(sizeof(U)+sizeof(uint32_t))+W(nd)*4;
 W post=g*(sizeof(Node)+4*sizeof(U)+4)+W(2)*n*4+W(nd)*4+8;
 return std::max(build,post)+sizeof(Node)*128+sizeof(U)*128;
}
extern "C" U sg_prep_bound(U n,U nd)noexcept{
 try{return checked(prep_bound(n,nd));}catch(...){return UINT64_MAX;}
}
struct PairHash{
 std::vector<U>key;std::vector<uint32_t>id;U mask;
 explicit PairHash(U n):key(pow2(std::max<W>(2,W(2)*n))),id(key.size()),mask(key.size()-1){}
 static U mix(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
 uint32_t get(uint32_t a,uint32_t b,std::vector<Node>&G,U&work){
  U k=U(a)<<32|b,p=mix(k)&mask;
  for(;;p=(p+1)&mask){++work;if(!id[p]){if(G.size()>=NIL)throw std::length_error("grammar ID");
    U n=G[a].len+G[b].len;uint32_t x=uint32_t(G.size());G.push_back({a,b,n});key[p]=k;id[p]=x;return x;}
   if(key[p]==k)return id[p];}
 }
 W named()const{return W(key.capacity())*8+W(id.capacity())*4;}
};
struct Handle{
 std::vector<Node>G;std::vector<uint32_t>roots,post,heap;
 std::vector<U>count,pot,off;
 U n=0,docs=0,profile_start=0;PrepStats st{};
 W named()const{return W(G.capacity())*sizeof(Node)+W(roots.capacity()+post.capacity()+heap.capacity())*4+
  W(count.capacity()+pot.capacity()+off.capacity())*8;}
 bool less(uint32_t a,uint32_t b)const{
  return pot[a]!=pot[b]?pot[a]<pot[b]:count[a]!=count[b]?count[a]<count[b]:a>b;
 }
 void peak(W extra,U cap){W z=named()+extra;if(z>cap)throw std::length_error("grammar named cap");st.peak_named=std::max(st.peak_named,checked(z));}
 template<class F>void visit(const U*O,F f,Clock::time_point start,double seconds){
  // Depth is bounded by binary carry construction + final fold; no
  // recursion per byte. Small fixed stack bound follows 64-bit length.
  std::array<std::pair<uint32_t,U>,128>stack{};
  for(U d=0;d<docs;d++){
   if(roots[d]==NIL)continue;
   size_t k=0;stack[k++]={roots[d],O[d]};
   while(k){timecheck(start,seconds);auto [x,a]=stack[--k];const auto&z=G[x];++st.work;
    U b=a+z.len;if(b>O[d+1])throw std::logic_error("SLP occurrence");
    if(b<O[d+1])f(x,b);
    if(z.l!=NIL){if(k+2>stack.size())throw std::length_error("SLP stack");stack[k++]={z.r,a+G[z.l].len};stack[k++]={z.l,a};}
   }
  }
 }
};
extern "C" void* sg_prepare(const uint8_t*raw,U N,const U*O,U nd,const U*prefix,
 U requested_docs,U cap,double seconds,PrepStats*out)noexcept{
 auto start=Clock::now();Handle*h=nullptr;PrepStats s{};
 if(!out)return nullptr;
 try{
  if(!raw||!O||!prefix||!std::isfinite(seconds)||seconds<=0||!cap||N>=NIL||requested_docs>nd||O[0]||O[nd]!=N)throw std::invalid_argument("actual source grammar contract");
  for(U d=0;d<nd;d++)if(O[d]>O[d+1])throw std::invalid_argument("doc offsets");
  U wanted=O[requested_docs];if(prep_bound(wanted,requested_docs)>cap)throw std::length_error("grammar upper");
  h=new Handle;h->G.reserve(size_t(wanted)+256);h->roots.reserve(requested_docs);
  for(unsigned c=0;c<256;c++)h->G.push_back({NIL,c,1});
  {
   PairHash H(wanted);h->peak(H.named(),cap);
   std::array<std::pair<unsigned,uint32_t>,64>carry{};
   for(U d=0;d<requested_docs;d++){
    timecheck(start,seconds);
    // Choose a resource-only prefix BEFORE inspecting any following
    // probability/profile. Forecast is named visit count times measured
    // build cost, not a guarantee or a statistical selection.
    if(h->n&&h->st.work){
     double per=elapsed(start)/double(h->st.work);
     W more=W(2)*(O[d+1]-O[d])+W(4)*O[d+1]+W(3)*(O[d+1]+256);
     h->st.forecast=elapsed(start)+per*double(more);
     if(h->st.forecast>seconds)break;
    }
    size_t k=0;
    for(U i=O[d];i<O[d+1];i++){
     timecheck(start,seconds);++h->st.work;uint32_t x=raw[i];unsigned lev=0;
     while(k&&carry[k-1].first==lev){x=H.get(carry[--k].second,x,h->G,h->st.work);++lev;}
     if(k>=carry.size())throw std::length_error("carry depth");carry[k++]={lev,x};
    }
    uint32_t x=NIL;for(size_t j=0;j<k;j++)x=x==NIL?carry[j].second:H.get(x,carry[j].second,h->G,h->st.work);
    h->roots.push_back(x);++h->docs;h->n=O[d+1];
   }
  }
  h->st.build_seconds=elapsed(start);
  if(!h->docs||!h->n)throw std::length_error("no completed source cohort");
  size_t g=h->G.size();
  h->count.resize(g);h->pot.resize(g);h->off.resize(g+1);
  h->peak(0,cap);
  // Actual empirical following positions and exact old-NLL ceilings.
  h->visit(O,[&](uint32_t x,U b){
   ++h->count[x];if(prefix[b+1]<prefix[b])throw std::invalid_argument("NLL prefix");
   h->pot[x]=checked(W(h->pot[x])+prefix[b+1]-prefix[b]);
  },start,seconds);
  U z=0;for(size_t i=0;i<g;i++){
   timecheck(start,seconds);h->off[i]=z;if(h->count[i]>1)z=checked(W(z)+h->count[i]);
  }h->off[g]=z;
  h->post.resize(z);h->heap.reserve(g);
  {
   std::vector<U>cur(h->off.begin(),h->off.end());h->peak(W(cur.capacity())*8,cap);
   h->visit(O,[&](uint32_t x,U b){if(h->count[x]>1){if(cur[x]>=h->off[x+1])throw std::logic_error("postings count");h->post[cur[x]++]=uint32_t(b);}},start,seconds);
   for(size_t i=0;i<g;i++)if(h->count[i]>1&&cur[i]!=h->off[i+1])throw std::logic_error("postings coverage");
  }
  for(uint32_t i=0;i<g;i++)if(h->count[i]>1)h->heap.push_back(i);
  auto less=[&](uint32_t a,uint32_t b){return h->less(a,b);};
  std::make_heap(h->heap.begin(),h->heap.end(),less);timecheck(start,seconds);
  h->peak(0,cap);h->st.n=h->n;h->st.docs=h->docs;h->st.nodes=g;
  h->st.profiles=h->heap.size();h->st.postings=z;
  h->st.profile_seconds=elapsed(start)-h->st.build_seconds;h->st.seconds=elapsed(start);
  *out=h->st;return h;
 }catch(...){if(h){s=h->st;delete h;}s.reason=1;s.seconds=elapsed(start);*out=s;return nullptr;}
}
extern "C" void sg_close(void*p)noexcept{delete static_cast<Handle*>(p);}
extern "C" U sg_named(void*p)noexcept{
 try{return checked(static_cast<Handle*>(p)->named());}catch(...){return UINT64_MAX;}
}
extern "C" int sg_next(void*p,U*out)noexcept{
 try{auto*h=static_cast<Handle*>(p);if(!out||h->heap.empty())return 1;
  std::pop_heap(h->heap.begin(),h->heap.end(),[&](uint32_t a,uint32_t b){return h->less(a,b);});
  uint32_t x=h->heap.back();h->heap.pop_back();out[0]=x;out[1]=h->count[x];out[2]=h->pot[x];return 0;
 }catch(...){return 2;}
}
struct FitStats{
 U n=0,head=0,base0=0,native0=0,base1=0,native1=0,passes=0,reason=0;
 double seconds=0;
};
static long double pvalue(S p){
 if(!p.m||p.e>std::numeric_limits<int>::max()||p.e<std::numeric_limits<int>::min())throw std::length_error("proposal exponent");
 long double v=std::ldexp((long double)p.m,int(p.e));
 if(!(v>0&&v<=1)||!std::isfinite(v))throw std::length_error("proposal probability");
 return v;
}
// Numeric proposal ONLY. Search/acceptance uses directed integer scores.
// Actual profile size supplies the ticket grid: two rounded components
// at denominator D=floor(3 n/8)+1 have a <8-bit theorem if exact ceil
// of each chosen weight. This floating proposal is NOT that certificate;
// actual directed replay is authoritative.
extern "C" int sg_fit(void*p,U profile,const uint8_t*raw,const R*P,U N,
 U cap,double seconds,U*hist,FitStats*out)noexcept{
 auto start=Clock::now();FitStats s{};
 try{
  auto*h=static_cast<Handle*>(p);
  if(!raw||!P||!hist||!out||profile!=NIL&&profile>=h->G.size()||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("profile contract");
  U n=profile==NIL?h->n:h->off[profile+1]-h->off[profile];s.n=n;
  if(!n){*out=s;return 0;}
  if(W(n)*sizeof(long double)>cap)throw std::length_error("profile scratch");
  std::fill(hist,hist+256,0);std::array<long double,256>A{};
  auto pos=[&](U j){return profile==NIL?h->profile_start+j:U(h->post[h->off[profile]+j]);};
  for(U j=0;j<n;j++){
   timecheck(start,seconds);U i=pos(j);if(i>=N)throw std::logic_error("actual profile position");unsigned y=raw[i];++hist[y];A[y]+=1/pvalue(P[i].hi);
  }s.head=std::max_element(A.begin(),A.end())-A.begin();
  U D=checked(W(3)*n/8+1);
  std::vector<long double>z(n);
  for(unsigned mode=0;mode<2;mode++){
   for(U j=0;j<n;j++){
    timecheck(start,seconds);U i=pos(j);unsigned y=raw[i];long double r=mode?(long double)hist[y]/n:(y==s.head?1.L:0.L);
    z[j]=r/pvalue(P[i].hi)-1;
   }
   auto derivative=[&](long double a){
    long double v=0;for(auto x:z){timecheck(start,seconds);long double d=1+a*x;if(d<=0)return -std::numeric_limits<long double>::infinity();v+=x/d;}
    ++s.passes;if(!std::isfinite(v))throw std::length_error("proposal derivative");return v;
   };
   if(!(derivative(0)>0))continue;
   long double l=0,r=1;
   // Bisection until proposed rounded tickets stabilize (no arbitrary
   // tolerance). Numerical derivative/rounding only generate a row.
   while(std::ceil(D*l)!=std::ceil(D*r)||std::ceil(D*(1-l))!=std::ceil(D*(1-r))){
    timecheck(start,seconds);long double t=(l+r)/2;if(t==l||t==r)break;
    if(derivative(t)>0)l=t;else r=t;
   }
   long double t=(l+r)/2;U b=std::max<U>(1,U(std::ceil(D*(1-t)))),u=std::max<U>(1,U(std::ceil(D*t)));
   if(mode){s.base1=b;s.native1=u;}else{s.base0=b;s.native0=u;}
  }
  s.seconds=elapsed(start);*out=s;return 0;
 }catch(...){s.reason=1;s.seconds=elapsed(start);if(out)*out=s;return 1;}
}
extern "C" int sg_direct_fit(U begin,U end,const uint8_t*raw,const R*P,U N,
 U cap,double seconds,U*hist,FitStats*out)noexcept{
 if(begin>end||end>N)return 2;Handle h;h.n=end-begin;h.profile_start=begin;
 return sg_fit(&h,NIL,raw,P,N,cap,seconds,hist,out);
}
static std::pair<I,I> pairticks(R r,frozen_context::Log&L){
 auto q=L.interval(r);if(q.first>q.second||q.first<INT64_MIN||q.second>INT64_MAX)throw std::overflow_error("directed score tick");
 return {I(q.first),I(q.second)};
}
static R ratio_target(U base,U extra,U total,R p){
 if(!extra)return ncl_online::divR(ki(base),ki(total));
 // r=(base+extra/p)/total, positive outward. Old endpoint exact.
 return ncl_online::divR(kp(ki(base),ncl_online::divR(ki(extra),p)),ki(total));
}
extern "C" int sg_row(const uint8_t*raw,const R*P,U N,U base,const U*extra,
 unsigned bits,I*lo,I*hi,double seconds,NativeStats*out)noexcept{
 auto start=Clock::now();NativeStats s{};
 try{
  if(!raw||!P||!extra||!lo||!hi||!out||!base||!bits||bits>55||N>=NIL||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("actual row contract");
  W z=base;for(unsigned y=0;y<256;y++)z+=extra[y];U total=checked(z);
  std::vector<frozen_context::LogSlot>none;frozen_context::Score tele;
  frozen_context::Log L(bits,none,tele);
  auto fixed=(base==total)?std::pair<I,I>{0,0}:pairticks(ncl_online::divR(ki(base),ki(total)),L);
  QI a=0,b=0;
  for(U i=0;i<N;i++){
   timecheck(start,seconds);auto v=fixed;U u=extra[raw[i]];
   if(u){R q=kr(P[i]);if(!q.lo.m||cmpS(q.hi,norm(W(1),0,false))>0)throw std::logic_error("old actual positive probability");v=pairticks(ratio_target(base,u,total,q),L);++s.terms;}
   lo[i]=v.first;hi[i]=v.second;a+=v.first;b+=v.second;++s.events;
  }s.lo=word(a);s.hi=word(b);s.seconds=elapsed(start);*out=s;return 0;
 }catch(...){s.reason=1;s.seconds=elapsed(start);if(out)*out=s;return 1;}
}
extern "C" int sg_relax2(const uint8_t*raw,U N,const U*O,U nd,const I*hi,
 const uint8_t*allow,uint8_t*pred,U*counts,U*penalty,double seconds,NativeStats*out)noexcept{
 auto start=Clock::now();NativeStats s{};
 try{
  if(!raw||!O||!hi||!allow||!pred||!counts||!penalty||!out||N>=NIL||O[0]||O[nd]!=N||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("minimal two-state lift");
  for(unsigned j=0;j<512;j++)if(!allow[j]||allow[j]>3)throw std::invalid_argument("actual tied map domains");
  std::fill(counts,counts+1024,0);std::fill(penalty,penalty+1024,0);
  constexpr QI neg=-((QI(1)<<126));QI total=0;
  for(U d=0;d<nd;d++){
   if(O[d]>O[d+1])throw std::invalid_argument("doc offsets");
   QI a[2]={0,neg};
   for(U i=O[d];i<O[d+1];i++){
    timecheck(start,seconds);QI b[2]={neg,neg};unsigned y=raw[i];pred[2*i]=pred[2*i+1]=255;
    for(unsigned j=0;j<2;j++)if(a[j]!=neg){
     QI v=a[j]+(j?hi[i]:0);unsigned m=allow[2*y+j];
     for(unsigned t=0;t<2;t++)if(m&(1u<<t))if(v>b[t]){b[t]=v;pred[2*i+t]=j;}
    }a[0]=b[0];a[1]=b[1];++s.events;
   }
   unsigned t=a[1]>a[0];total+=a[t];
   // Exact max suffix continuation on this relaxation. Demand penalties
   // are proposal/branch ordering only, never exclusion of tied models.
   QI B[2]={0,0};
   for(U i=O[d+1];i-->O[d];){
    timecheck(start,seconds);unsigned y=raw[i],j=pred[2*i+t];if(j>1)throw std::logic_error("backtrace");
    unsigned m=allow[2*y+j];QI v=neg;
    for(unsigned k=0;k<2;k++)if(m&(1u<<k))v=std::max(v,B[k]);
    if(B[t]!=v)throw std::logic_error("max suffix witness");
    ++counts[4*y+2*j+t];
    for(unsigned k=0;k<2;k++)if(m&(1u<<k)){
     W z=W(v-B[k])+penalty[4*y+2*j+k];penalty[4*y+2*j+k]=z>UINT64_MAX?UINT64_MAX:U(z);
    }
    QI C[2]={neg,neg};for(unsigned k=0;k<2;k++){
     unsigned q=allow[2*y+k];for(unsigned z=0;z<2;z++)if(q&(1u<<z))C[k]=std::max(C[k],B[z]);
     if(k)C[k]+=hi[i];
    }B[0]=C[0];B[1]=C[1];t=j;
   }
   if(t||B[0]!=a[a[1]>a[0]])throw std::logic_error("complete relaxed path");
   ++s.docs;
  }
  s.hi=word(total);s.seconds=elapsed(start);*out=s;return 0;
 }catch(...){s.reason=1;s.seconds=elapsed(start);if(out)*out=s;return 1;}
}
extern "C" int sg_replay(const uint8_t*raw,U N,const U*O,U nd,const I*lo,const I*hi,
 unsigned K,const uint8_t*row,const uint8_t*table,double seconds,NativeStats*out)noexcept{
 auto start=Clock::now();NativeStats s{};
 try{
  if(!raw||!O||!lo||!hi||!row||!table||!out||!K||K>2||N>=NIL||O[0]||O[nd]!=N||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("decoded recurrence");
  for(unsigned j=0;j<K;j++)if(row[j]>1)throw std::invalid_argument("decoded actual row");
  for(unsigned i=0;i<256*K;i++)if(table[i]>=K)throw std::invalid_argument("decoded actual transition");
  QI a=0,b=0;std::array<unsigned,256>seen{};
  for(U d=0;d<nd;d++){
   if(O[d]>O[d+1])throw std::invalid_argument("actual offsets");unsigned j=0;
   for(U i=O[d];i<O[d+1];i++){
    timecheck(start,seconds);if(row[j]){a+=lo[i];b+=hi[i];++s.terms;}
    unsigned y=raw[i];if(i+1<O[d+1])seen[y]|=1u<<j;
    j=table[y*K+j];++s.events;
   }++s.docs;
  }
  if(K==2)for(unsigned y=0;y<256;y++)if(seen[y]==3&&table[2*y]!=table[2*y+1])++s.witnesses;
  s.lo=word(a);s.hi=word(b);s.seconds=elapsed(start);*out=s;return 0;
 }catch(...){s.reason=1;s.seconds=elapsed(start);if(out)*out=s;return 1;}
}
// Actual unrestricted one-previous-byte controller raw-score envelope for
// this row pair (state0 at every BOS, next state only a function of last byte).
extern "C" int sg_short(const uint8_t*raw,U N,const U*O,U nd,const I*lo,const I*hi,
 Word*L,Word*H,double seconds,NativeStats*out)noexcept{
 auto start=Clock::now();NativeStats s{};
 try{
  if(!raw||!O||!lo||!hi||!L||!H||!out||O[0]||O[nd]!=N||!std::isfinite(seconds)||seconds<=0)throw std::invalid_argument("short comparator");
  QI l[257]{},h[257]{};
  for(U d=0;d<nd;d++){
   if(O[d]>O[d+1])throw std::invalid_argument("actual offsets");
   if(O[d]<O[d+1]){l[256]+=lo[O[d]];h[256]+=hi[O[d]];}
   for(U i=O[d]+U(O[d]<O[d+1]);i<O[d+1];i++){
    timecheck(start,seconds);unsigned y=raw[i-1];l[y]+=lo[i];h[y]+=hi[i];++s.events;
   }++s.docs;
  }
  QI upper=0;for(unsigned y=0;y<257;y++){L[y]=word(l[y]);H[y]=word(h[y]);upper+=std::max<QI>(0,h[y]);}
  s.hi=word(upper);s.seconds=elapsed(start);*out=s;return 0;
 }catch(...){s.reason=1;s.seconds=elapsed(start);if(out)*out=s;return 1;}
}
} // namespace source_grammar_native
