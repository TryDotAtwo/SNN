// WCA1 native weighted positive expression evaluator, shared graph descriptors.
// CPU exact u64/u128/GMP, tied all-use hybrid deltas, outward root event ABI.
// No parser, corpus or supervised observation rows.
#include "native_grouped_dictionary.cpp"
struct WCMeta{Z bound;U degree,bits,offset;unsigned route;};
struct WCPlan{U nodes,terms,small,medium,big,maxbits,maxdegree,logical_bytes,kernel_max,base_mass;double seconds;};
struct WCRun{U full,direct,reused,equal,group_products,node_values,max_actual_bits,groups,delta_groups,model_named_bytes;double compile_seconds,total_seconds;};
struct WCRow{uint32_t a,b;U offset;};
struct WCQuery{uint32_t node,pad;U begin,count;}; // NIL32 node => proper base
struct WCPoint{U m;I e;}; struct WCInterval{WCPoint lo,hi;};
struct WCRule{U reserve=0;std::vector<std::pair<uint32_t,U>>res;PairPlan p;};
struct WCChange{std::vector<U>oldv,newv;PairPlan p;};
using WCModel=std::map<U,std::vector<U>>;
static_assert(sizeof(WCPlan)==88&&sizeof(WCRun)==96&&sizeof(WCRow)==16&&sizeof(WCQuery)==24&&sizeof(WCInterval)==32,"WCA ABI");
struct WRefuse:std::runtime_error{using std::runtime_error::runtime_error;};
using WCClock=std::chrono::steady_clock;
static double wc_elapsed(WCClock::time_point t){return std::chrono::duration<double>(WCClock::now()-t).count();}
static void wc_time(WCClock::time_point t,double sec){if(sec>=0&&wc_elapsed(t)>=sec)throw WRefuse("deadline");}
static U wc_add(U a,U b){return addn(a,b);}
static U wc_width(U x){return x?64-__builtin_clzll(x):0;}
static U wc_width(W x){return x>>64?64+wc_width(U(x>>64)):wc_width(U(x));}
static U wc_width(const Z&x){return bbits(x);}
struct WCStructure{
 uint32_t C;U d=0,Kmax,cap,sn=0,mn=0,bn=0,channels;std::vector<U>B;std::vector<BN>N;std::vector<BT>E;std::vector<WCMeta>M;WCPlan plan{};
 WCStructure(uint32_t c,U km,const U*b,const BN*n,U J,const BT*e,U R,U cap_,U ch,double sec):
 C(c),Kmax(km),cap(cap_),channels(ch),B(b,b+c),N(n,n+J),E(e,e+R){
  auto start=WCClock::now();
  if(!C||C>=UINT32_MAX||!J||J>=UINT32_MAX||!Kmax||!channels||channels>2||J>SIZE_MAX/(U(C)+1))throw WRefuse("header");
  for(U x:B){if(!x)throw WRefuse("positive base");d=wc_add(d,x);}
  M.resize(J);U off=0;W limbs=0,meta=0;
  for(U j=0;j<J;j++){
   wc_time(start,sec);auto n=N[j];auto&v=M[j];
   if(!n.count||n.kind>1||n.begin!=off||n.begin>R||n.count>R-n.begin)throw WRefuse("node terms");
   off+=n.count;v.bound=0;v.degree=0;
   for(U i=n.begin;i<off;i++){
    wc_time(start,sec);auto t=E[i];if(!t.m)throw WRefuse("positive coefficient");
    U L=1;Z x=bz(t.m);
    if(n.kind==0){if(t.a>C||t.b!=UINT32_MAX)throw WRefuse("leaf");x*=bz(d);}
    else{if(t.a>=j||t.b>=j)throw WRefuse("dependency");L=wc_add(M[t.a].degree,M[t.b].degree);x*=M[t.a].bound;x*=M[t.b].bound;x*=bz(Kmax);}
    if(v.degree&&v.degree!=L)throw WRefuse("mixed leaf degrees");v.degree=L;v.bound+=x;
   }
   v.bits=bbits(v.bound);if(!v.bits)throw WRefuse("positive bound");
   meta+=W(mpz_size(v.bound.get_mpz_t()))*sizeof(mp_limb_t);
   U stride=U(C)+1;
   if(v.bits<=64){v.route=0;v.offset=sn;sn=wc_add(sn,stride);plan.small++;}
   else if(v.bits<=128){v.route=1;v.offset=mn;mn=wc_add(mn,stride);plan.medium++;}
   else{v.route=2;v.offset=bn;bn=wc_add(bn,stride);plan.big++;limbs+=W(stride)*((v.bits+GMP_NUMB_BITS-1)/GMP_NUMB_BITS)*sizeof(mp_limb_t);}
   plan.maxbits=std::max(plan.maxbits,v.bits);plan.maxdegree=std::max(plan.maxdegree,v.degree);
  }
  if(off!=R)throw WRefuse("unused expression terms");
  W mem=sizeof(WCStructure)+W(J)*(sizeof(BN)+sizeof(WCMeta))+W(R)*sizeof(BT)+W(C)*sizeof(U)+meta;
  mem+=channels*(W(J)*sizeof(uint8_t)+W(C)*2*sizeof(U)+2*(W(sn)*sizeof(U)+W(mn)*sizeof(W)+W(bn)*sizeof(Z)+limbs));
  if(mem>cap||mem>UINT64_MAX||sn>SIZE_MAX/sizeof(U)||mn>SIZE_MAX/sizeof(W)||bn>SIZE_MAX/sizeof(Z))throw WRefuse("chart named payload");
  plan.nodes=J;plan.terms=R;plan.logical_bytes=U(mem);plan.kernel_max=Kmax;plan.base_mass=d;plan.seconds=wc_elapsed(start);
 }
};
struct WCHandle{
 std::shared_ptr<const WCStructure> S;
 const uint32_t&C;const U&d,&Kmax,&cap;const std::vector<U>&B;const std::vector<BN>&N;const std::vector<BT>&E;const std::vector<WCMeta>&M;const WCPlan&plan;
 U g0=0,new_g0=0;std::vector<U>def,new_def;BChart base,alt;WCModel oldmodel,newmodel;std::vector<uint8_t>dirty;
 bool ready=false,available=false,allow_zero=false;
 WCHandle(std::shared_ptr<const WCStructure> s,bool zero,double sec):S(std::move(s)),C(S->C),d(S->d),Kmax(S->Kmax),cap(S->cap),B(S->B),N(S->N),E(S->E),M(S->M),plan(S->plan),allow_zero(zero){
  auto start=WCClock::now();dirty.resize(N.size());
  for(BChart*z:{&base,&alt}){
   z->a.resize(S->sn);z->b.resize(S->mn);z->c.resize(S->bn);
   for(auto&v:M)if(v.route==2){wc_time(start,sec);for(U y=0;y<=C;y++)mpz_realloc2(z->c[v.offset+y].get_mpz_t(),v.bits);}
  }
 }
 std::vector<U> default_row(U g)const{
  if((!allow_zero&&!g)||W(d)*g>Kmax)throw WRefuse("default row envelope");
  std::vector<U>z;for(U x:B)z.push_back(x*g);return z;
 }
 const BChart& source(uint32_t j,bool cand)const{return cand&&dirty[j]?alt:base;}
 template<class T>T val(uint32_t j,uint32_t y,bool cand)const{
  const auto&v=M[j];const auto&s=source(j,cand);U i=v.offset+y;
  if constexpr(std::is_same<T,U>::value){if(v.route)throw WRefuse("narrow route");return s.a[i];}
  if constexpr(std::is_same<T,W>::value){if(v.route==2)throw WRefuse("narrow route");return v.route? s.b[i]:W(s.a[i]);}
  if constexpr(std::is_same<T,Z>::value){return v.route==0?bz(s.a[i]):v.route==1?bz128(s.b[i]):s.c[i];}
 }
 template<class T>T* dest(uint32_t j,bool c){
  auto&s=c?alt:base;U i=M[j].offset;
  if constexpr(std::is_same<T,U>::value)return s.a.data()+i;
  if constexpr(std::is_same<T,W>::value)return s.b.data()+i;
  if constexpr(std::is_same<T,Z>::value)return s.c.data()+i;
 }
 WCModel rows(const WCRow*r,U R,const U*z,U ZN,const std::vector<U>&dflt)const{
  WCModel m;
  for(U i=0;i<R;i++){
   auto t=r[i];if(t.a>=C||t.b>=C||t.offset>ZN||C>ZN-t.offset)throw WRefuse("row");
   U mass=0;std::vector<U>v(z+t.offset,z+t.offset+C);
   for(auto x:v){if(!x&&!allow_zero)throw WRefuse("positive weighted row");mass=wc_add(mass,x);}
   if(mass>Kmax||v==dflt||!m.emplace(U(t.a)*C+t.b,std::move(v)).second)throw WRefuse("row bound/duplicate/default");
  }return m;
 }
 const std::vector<U>& lookup(const WCModel&m,U key,const std::vector<U>&dflt)const{auto q=m.find(key);return q==m.end()?dflt:q->second;}
 std::vector<WCRule> groups(const WCModel&m,WCRun&st)const{
  std::map<std::vector<U>,std::vector<BP>>D;
  for(auto&x:m)D[x.second].push_back({uint32_t(x.first/C),uint32_t(x.first%C)});
  std::vector<WCRule>A;for(auto&x:D){
   WCRule r;r.reserve=UINT64_MAX;
   for(U y=0;y<C;y++)r.reserve=std::min(r.reserve,x.first[y]/B[y]);
   for(U y=0;y<C;y++){U v=x.first[y]-r.reserve*B[y];if(v)r.res.push_back({uint32_t(y),v});}
   r.p=pairplan(std::move(x.second));st.model_named_bytes=wc_add(st.model_named_bytes,r.p.bytes+r.res.size()*sizeof(r.res[0])+sizeof(WCRule));A.push_back(std::move(r));
  }st.groups=A.size();return A;
 }
 std::vector<WCChange> changes(const WCModel&m,WCRun&st)const{
  std::vector<U>K;for(auto&x:oldmodel)K.push_back(x.first);for(auto&x:m)K.push_back(x.first);
  std::sort(K.begin(),K.end());K.erase(std::unique(K.begin(),K.end()),K.end());
  std::map<std::pair<std::vector<U>,std::vector<U>>,std::vector<BP>>D;
  for(U k:K){const auto&a=lookup(oldmodel,k,def),&b=lookup(m,k,def);if(a!=b)D[{a,b}].push_back({uint32_t(k/C),uint32_t(k%C)});}
  std::vector<WCChange>A;for(auto&x:D){auto p=pairplan(std::move(x.second));st.model_named_bytes=wc_add(st.model_named_bytes,p.bytes+2*U(C)*sizeof(U)+sizeof(WCChange));A.push_back({x.first.first,x.first.second,std::move(p)});}
  st.delta_groups=A.size();return A;
 }
 template<class T>T contract(uint32_t j,const PairPlan&p,bool cand,WCRun&st)const{
  T h=0;auto n=N[j];
  for(U i=n.begin;i<n.begin+n.count;i++){
   auto t=E[i];T w=0;
   if(p.grouped())for(auto r:p.rect){
    T a=0,b=0;for(U k=r.ao;k<U(r.ao)+r.an;k++)a+=val<T>(t.a,p.labels[k],cand);
    for(U k=r.bo;k<U(r.bo)+r.bn;k++)b+=val<T>(t.b,p.labels[k],cand);w+=a*b;st.group_products++;
   }else for(auto q:p.edges){w+=val<T>(t.a,q.first,cand)*val<T>(t.b,q.second,cand);st.group_products++;}
   h+=w*T(t.m);
  }return h;
 }
 template<class T>void finish(uint32_t j,T*z,WCRun&st){
  T m=0;for(U y=0;y<C;y++)m+=z[y];
  if((!allow_zero&&m<=0)||m<0||m>bnum<T>(M[j].bound))throw WRefuse("positive structural envelope");
  z[C]=m;st.node_values+=U(C)+1;st.max_actual_bits=std::max(st.max_actual_bits,wc_width(m));
 }
 template<class T>void full(uint32_t j,const std::vector<WCRule>&A,bool cand,U g,WCRun&st){
  auto n=N[j];T*z=dest<T>(j,cand);std::fill(z,z+C+1,T(0));
  if(n.kind==0){
   for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=E[i];if(t.a<C)z[t.a]+=T(t.m)*d;
    else for(U y=0;y<C;y++)z[y]+=T(t.m)*B[y];
   }
  }else{
   T untouched=0,reserve=0;
   for(U i=n.begin;i<n.begin+n.count;i++){auto t=E[i];untouched+=val<T>(t.a,C,cand)*val<T>(t.b,C,cand)*T(t.m);}
   for(auto&r:A){
    T h=contract<T>(j,r.p,cand,st);if(h>untouched)throw WRefuse("disjoint overrides");untouched-=h;
    reserve+=h*r.reserve;for(auto y:r.res)z[y.first]+=h*y.second;
   }
   reserve+=untouched*g;for(U y=0;y<C;y++)z[y]+=reserve*B[y];
  }finish(j,z,st);
 }
 template<class T>bool direct(uint32_t j,const std::vector<WCChange>&A,WCRun&st){
  T*z=dest<T>(j,true);const T*a=dest<T>(j,false);bool any=false;
  for(auto&r:A){
   T h=contract<T>(j,r.p,false,st);if(!h)continue;
   if(!any){std::copy(a,a+C,z);any=true;}
   for(U y=0;y<C;y++){T x=h*r.oldv[y];if(x>z[y])throw WRefuse("hybrid removal");z[y]-=x;z[y]+=h*r.newv[y];}
  }
  if(any)finish(j,z,st);return any;
 }
 template<class T>bool same(uint32_t j){auto*a=dest<T>(j,false),*b=dest<T>(j,true);return std::equal(a,a+C+1,b);}
 void eval(uint32_t j,const std::vector<WCRule>&A,bool cand,U g,WCRun&st){switch(M[j].route){case 0:full<U>(j,A,cand,g,st);break;case 1:full<W>(j,A,cand,g,st);break;default:full<Z>(j,A,cand,g,st);}}
 bool delta(uint32_t j,const std::vector<WCChange>&A,WCRun&st){switch(M[j].route){case 0:return direct<U>(j,A,st);case 1:return direct<W>(j,A,st);default:return direct<Z>(j,A,st);}}
 bool equal(uint32_t j){switch(M[j].route){case 0:return same<U>(j);case 1:return same<W>(j);default:return same<Z>(j);}}
 WCRun run(WCModel model,U g,std::vector<U>dflt,bool cand,double sec,WCClock::time_point start,U model_extra=0){
  available=false;if(cand!=ready)throw WRefuse("incumbent state");
  WCRun st{};std::fill(dirty.begin(),dirty.end(),0);bool changed_default=cand&&g!=g0;
  for(auto&x:oldmodel)st.model_named_bytes=wc_add(st.model_named_bytes,sizeof(x)+U(C)*sizeof(U));
  for(auto&x:model)st.model_named_bytes=wc_add(st.model_named_bytes,sizeof(x)+U(C)*sizeof(U));
  if(cand&&!changed_default&&model==oldmodel){
   if(W(plan.logical_bytes)+st.model_named_bytes+model_extra>cap)throw WRefuse("unchanged model named payload");
   st.reused=N.size();st.total_seconds=st.compile_seconds=wc_elapsed(start);newmodel=std::move(model);new_g0=g;new_def=std::move(dflt);available=true;return st;
  }
  auto A=groups(model,st);auto D=cand&&!changed_default?changes(model,st):std::vector<WCChange>{};
  st.compile_seconds=wc_elapsed(start);if(W(plan.logical_bytes)+st.model_named_bytes+model_extra>cap)throw WRefuse("chart plus model named payload");
  for(uint32_t j=0;j<N.size();j++){
   wc_time(start,sec);auto n=N[j];bool child=false;
   if(cand&&n.kind)for(U i=n.begin;i<n.begin+n.count;i++)if(dirty[E[i].a]||dirty[E[i].b]){child=true;break;}
   if(!cand||changed_default||child){eval(j,A,cand,g,st);st.full++;dirty[j]=cand;}
   else if(n.kind&&!D.empty()&&delta(j,D,st)){dirty[j]=1;st.direct++;}
   else st.reused++;
   if(cand&&dirty[j]&&equal(j)){dirty[j]=0;st.equal++;}
  }
  st.total_seconds=wc_elapsed(start);if(cand){newmodel=std::move(model);new_g0=g;new_def=std::move(dflt);available=true;}else{oldmodel=std::move(model);g0=g;def=std::move(dflt);ready=true;}return st;
 }
 void commit(){
  if(!available)throw WRefuse("no candidate");
  for(uint32_t j=0;j<N.size();j++)if(dirty[j]){
   auto&v=M[j];U i=v.offset;
   if(v.route==0)std::copy(alt.a.data()+i,alt.a.data()+i+C+1,base.a.data()+i);
   else if(v.route==1)std::copy(alt.b.data()+i,alt.b.data()+i+C+1,base.b.data()+i);
   else for(U y=0;y<=C;y++)mpz_swap(alt.c[i+y].get_mpz_t(),base.c[i+y].get_mpz_t());
  }
  oldmodel=std::move(newmodel);g0=new_g0;def=std::move(new_def);available=false;std::fill(dirty.begin(),dirty.end(),0);
 }
 Z get(uint32_t j,uint32_t y,bool cand)const{
  if(y>C||!ready||(cand&&!available))throw WRefuse("unavailable root");
  if(j==UINT32_MAX)return allow_zero?Z(0):bz(y==C?d:B[y]);
  if(j>=M.size())throw WRefuse("root index");return val<Z>(j,y,cand);
 }
};
static WCInterval wc_prob(const Z&a,const Z&b){
 if(a<0||b<=0||a>b)throw WRefuse("proper event numerator");if(!a)return {};
 U A=bbits(a),B=bbits(b);if(B>=U(INT64_MAX)-64)throw WRefuse("probability exponent width");
 I e=I(A)-I(B);Z z=a;if(e<0)z<<=U(-e);else if(e>0)throw WRefuse("ratio >1");
 if(z<b)--e;
 // Choose normalized 64-bit mantissa m, a/b = m*2^(e-63)+r.
 U shift=U(63-e);Z num=a<<shift,m,r;mpz_tdiv_qr(m.get_mpz_t(),r.get_mpz_t(),num.get_mpz_t(),b.get_mpz_t());
 if(bbits(m)!=64)throw WRefuse("normalized mantissa");
 WCInterval out{{bnum<U>(m),e-63},{bnum<U>(m),e-63}};
 if(r!=0){if(out.hi.m==UINT64_MAX){out.hi.m=U(1)<<63;out.hi.e++;}else out.hi.m++;}
 return out;
}
// Single full-law API retained (v2 internal shared structure).
extern "C" void* wc_create(uint32_t C,U bound,U g0,const U*B,const BN*N,U J,const BT*E,U R,U cap,double sec,WCPlan*p,int*status)noexcept{
 try{if(!status||!p||!B||!N||!E||!R||!J||!C)return nullptr;*status=-1;
  auto t=WCClock::now();auto S=std::make_shared<WCStructure>(C,bound,B,N,J,E,R,cap,1,sec);
  double r=sec<0?-1:std::max(0.,sec-wc_elapsed(t));
  auto h=std::make_unique<WCHandle>(S,false,r);h->g0=g0;h->def=h->default_row(g0);*p=S->plan;p->seconds=wc_elapsed(t);*status=0;return h.release();
 }catch(...){if(status)*status=2;return nullptr;}
}
extern "C" void wc_free(void*h)noexcept{delete static_cast<WCHandle*>(h);}
extern "C" int wc_run(void*h,const WCRow*R,U n,const U*z,U ZN,int cand,double sec,WCRun*s)noexcept{
 try{if(!h||(!R&&n)||(!z&&ZN)||!s)return -1;auto&b=*static_cast<WCHandle*>(h);b.available=false;b.newmodel.clear();auto start=WCClock::now();auto d=b.default_row(b.g0);auto m=b.rows(R,n,z,ZN,d);*s=b.run(std::move(m),b.g0,std::move(d),cand!=0,sec,start);return 0;}catch(...){return 2;}
}
extern "C" int wc_commit(void*h)noexcept{try{if(!h)return -1;static_cast<WCHandle*>(h)->commit();return 0;}catch(...){return 2;}}
extern "C" int wc_probs(void*h,const WCQuery*R,U n,const uint32_t*y,U yn,int cand,double seconds,WCInterval*out)noexcept{
 try{
  if(!h||(!R&&n)||(!y&&yn)||(!out&&n))return -1;auto&b=*static_cast<WCHandle*>(h);auto start=WCClock::now();
  for(U j=0;j<n;j++){wc_time(start,seconds);auto q=R[j];if(q.pad||q.begin>yn||q.count>yn-q.begin)throw WRefuse("event query ABI");
   Z z=0;for(U k=q.begin;k<q.begin+q.count;k++){if(y[k]>=b.C||(k>q.begin&&y[k]<=y[k-1]))throw WRefuse("distinct sorted event labels");z+=b.get(q.node,y[k],cand);}
   out[j]=wc_prob(z,b.get(q.node,b.C,cand));
  }return 0;
 }catch(...){return 2;}
}
extern "C" int wc_export(void*h,const BReq*r,U n,int cand,void*out,U cap,U*off,U*need)noexcept{
 try{
  if(!h||(!r&&n)||!off||!need)return -1;auto&b=*static_cast<WCHandle*>(h);U p=0;off[0]=0;
  for(U i=0;i<n;i++){
   Z z=b.get(r[i].node,r[i].y,cand);U k=(bbits(z)+7)/8;
   if(out&&(p>cap||k>cap-p))throw WRefuse("export buffer");
   if(out&&k){size_t w=0;mpz_export(static_cast<char*>(out)+p,&w,-1,1,0,0,z.get_mpz_t());if(w!=k)throw WRefuse("export bytes");}
   p=wc_add(p,k);off[i+1]=p;
  }*need=p;return 0;
 }catch(...){return 2;}
}

// Shared full / masked-success chart plan. Same exact path/tree coefficient
// DAG and common integer gauge, independent positive channel arrays.
struct WSPlan{WCPlan shared;U channels;};
struct WSRun{WCRun full,success;double total_seconds;};
static_assert(sizeof(WSPlan)==96&&sizeof(WSRun)==200,"WSC ABI");
static U ws_model_bytes(uint32_t C,const WCModel&m){
 W r=W(m.size())*(sizeof(WCModel::value_type)+W(C)*sizeof(U));
 if(r>UINT64_MAX)throw WRefuse("model named width");return U(r);
}
struct WSHandle{
 std::shared_ptr<const WCStructure>S;std::unique_ptr<WCHandle>F,X;U gfull;bool ready=false,available=false;
 WSHandle(std::shared_ptr<const WCStructure>s,U g,double sec):S(std::move(s)),gfull(g){
  auto t=WCClock::now();F=std::make_unique<WCHandle>(S,false,sec);F->g0=g;F->def=F->default_row(g);double rem=sec<0?-1:std::max(0.,sec-wc_elapsed(t));X=std::make_unique<WCHandle>(S,true,rem);
 }
 void invalidate(){
  available=false;F->available=X->available=false;F->newmodel.clear();X->newmodel.clear();
 }
 void compare_masks(const WCModel&a,const WCModel&x,const std::vector<U>&d,const std::vector<U>&e)const{
  auto test=[](const auto&A,const auto&B){for(U y=0;y<A.size();y++)if(B[y]&&B[y]!=A[y])throw WRefuse("success mask must be binary subset of actual full row");};
  test(d,e);std::set<U>K;for(auto&q:a)K.insert(q.first);for(auto&q:x)K.insert(q.first);
  for(U k:K)test(F->lookup(a,k,d),X->lookup(x,k,e));
 }
 WSRun run(const WCRow*fr,U fn,const U*fz,U fzn,U gs,const WCRow*sr,U sn,const U*sz,U szn,bool cand,double sec){
  auto start=WCClock::now();invalidate();if(cand!=ready||gs!=0&&gs!=gfull)throw WRefuse("dual incumbent/default mask");
  auto d=F->default_row(gfull),e=X->default_row(gs);auto a=F->rows(fr,fn,fz,fzn,d),x=X->rows(sr,sn,sz,szn,e);
  compare_masks(a,x,d,e);wc_time(start,sec);
  WSRun out{};
  try{
   U extra=wc_add(ws_model_bytes(S->C,X->oldmodel),ws_model_bytes(S->C,x));
   out.full=F->run(std::move(a),gfull,std::move(d),cand,sec,start,extra);
   extra=ws_model_bytes(S->C,F->oldmodel);if(cand)extra=wc_add(extra,ws_model_bytes(S->C,F->newmodel));
   auto t=WCClock::now();double rem=sec<0?-1:std::max(0.,sec-wc_elapsed(start));
   out.success=X->run(std::move(x),gs,std::move(e),cand,rem,t,extra);
  }catch(...){
   invalidate();
   if(!cand){F->ready=X->ready=false;F->oldmodel.clear();X->oldmodel.clear();}
   throw;
  }
  out.total_seconds=wc_elapsed(start);
  if(cand)available=true;else ready=true;return out;
 }
 void getcheck(bool cand)const{if(!ready||(cand&&!available))throw WRefuse("no complete dual chart");}
 void commit(){
  getcheck(true);F->commit();X->commit();available=false;
 }
 Z get(uint32_t j,uint32_t y,bool cand,bool success)const{getcheck(cand);return (success?X:F)->get(j,y,cand);}
 WCInterval probability(uint32_t node,const uint32_t*y,U n,bool cand)const{
  getcheck(cand);Z z=F->get(node,S->C,cand),s=X->get(node,S->C,cand);if(s>z)throw WRefuse("masked mass > full");
  Z p=0;U b=0;
  for(U k=0;k<n;k++){if(y[k]>=S->C||(k&&y[k]<=y[k-1]))throw WRefuse("distinct sorted event labels");p+=X->get(node,y[k],cand);b=wc_add(b,S->B[y[k]]);}
  Z den=z*bz(S->d),num=p*bz(S->d)+(z-s)*bz(b);return wc_prob(num,den);
 }
 WCInterval successful(uint32_t node,bool cand)const{getcheck(cand);return wc_prob(X->get(node,S->C,cand),F->get(node,S->C,cand));}
};
extern "C" void* ws_create(uint32_t C,U bound,U g0,const U*B,const BN*N,U J,const BT*E,U R,U cap,double sec,WSPlan*p,int*status)noexcept{
 try{if(!status||!p||!B||!N||!E||!R||!J||!C)return nullptr;*status=-1;
  auto t=WCClock::now();auto S=std::make_shared<WCStructure>(C,bound,B,N,J,E,R,cap,2,sec);
  double r=sec<0?-1:std::max(0.,sec-wc_elapsed(t));auto h=std::make_unique<WSHandle>(S,g0,r);
  p->shared=S->plan;p->shared.seconds=wc_elapsed(t);p->channels=2;*status=0;return h.release();
 }catch(...){if(status)*status=2;return nullptr;}
}
extern "C" void ws_free(void*h)noexcept{delete static_cast<WSHandle*>(h);}
extern "C" int ws_run(void*h,const WCRow*fr,U fn,const U*fz,U fzn,U gs,const WCRow*sr,U sn,const U*sz,U szn,int cand,double sec,WSRun*out)noexcept{
 try{if(!h||!out||(!fr&&fn)||(!fz&&fzn)||(!sr&&sn)||(!sz&&szn))return -1;auto&b=*static_cast<WSHandle*>(h);*out=b.run(fr,fn,fz,fzn,gs,sr,sn,sz,szn,cand!=0,sec);return 0;}catch(...){return 2;}
}
extern "C" int ws_commit(void*h)noexcept{try{if(!h)return -1;static_cast<WSHandle*>(h)->commit();return 0;}catch(...){return 2;}}
extern "C" int ws_probs(void*h,const WCQuery*R,U n,const uint32_t*y,U yn,int cand,double seconds,WCInterval*out)noexcept{
 try{
  if(!h||(!R&&n)||(!y&&yn)||(!out&&n))return -1;auto&b=*static_cast<WSHandle*>(h);auto start=WCClock::now();
  for(U j=0;j<n;j++){wc_time(start,seconds);auto q=R[j];if(q.pad||q.begin>yn||q.count>yn-q.begin)throw WRefuse("event query ABI");
   out[j]=b.probability(q.node,q.count?y+q.begin:nullptr,q.count,cand!=0);
  }return 0;
 }catch(...){return 2;}
}
extern "C" int ws_success(void*h,const uint32_t*R,U n,int cand,double seconds,WCInterval*out)noexcept{
 try{
  if(!h||(!R&&n)||(!out&&n))return -1;auto&b=*static_cast<WSHandle*>(h);auto start=WCClock::now();
  for(U j=0;j<n;j++){wc_time(start,seconds);out[j]=b.successful(R[j],cand!=0);}return 0;
 }catch(...){return 2;}
}
extern "C" int ws_export(void*h,const BReq*r,U n,int cand,int success,void*out,U cap,U*off,U*need)noexcept{
 try{
  if(!h||(!r&&n)||!off||!need)return -1;auto&b=*static_cast<WSHandle*>(h);U p=0;off[0]=0;
  for(U i=0;i<n;i++){
   Z z=b.get(r[i].node,r[i].y,cand!=0,success!=0);U k=(bbits(z)+7)/8;
   if(out&&(p>cap||k>cap-p))throw WRefuse("export buffer");
   if(out&&k){size_t w=0;mpz_export(static_cast<char*>(out)+p,&w,-1,1,0,0,z.get_mpz_t());if(w!=k)throw WRefuse("export bytes");}
   p=wc_add(p,k);off[i+1]=p;
  }*need=p;return 0;
 }catch(...){return 2;}
}

