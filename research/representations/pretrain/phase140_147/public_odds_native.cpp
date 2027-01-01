// Exact directed grouped old-law public odds score. No observer/raw loader.
#include "ncl_online.cpp"
#include "proper_gate_gc.hpp"
namespace public_odds_native {
using namespace ncl_online;using R32=R;using Scalar=S;using QI=frozen_context::QI;
using proper_gate_gc::sub_pos;
struct Input{
 const uint8_t*raw;U N;const R*q;const uint32_t*leaf;const U*off;U docs;const U*mask;
 const U*breaks;U nb;const uint32_t*map;U leaves,groups;
 const U*pos;U npos,sparse;
};
struct Rate{R value,delta;U sign;}; // 0 exact identity, 1 r>1, 2 r<1
struct Row{U n=0,y=0;};
struct Rec{U key,m;I e;U n;}; // key=2*group+endpoint side
struct Tick{U lo,hi,negative;};
struct Score{Tick lo{},hi{};};
struct Stats{
 U requested=0,visited=0,active=0,docs=0,groups=0,models=0,complete=0,reason=0,
  named=0,records=0,unique=0,log_calls=0,log_hits=0,rate_evals=0,profile=0;
 double prepare_seconds=0,scan_seconds=0,score_seconds=0,seconds=0;
};
static_assert(sizeof(Input)==120&&sizeof(Rate)==72&&sizeof(Row)==16&&sizeof(Rec)==32&&sizeof(Tick)==24&&sizeof(Score)==48&&sizeof(Stats)==152);
static U addU(U a,U b=1){return checked(W(a)+b);}
static bool aligned(const void*p,size_t a){return p&&reinterpret_cast<uintptr_t>(p)%a==0;}
template<class T>static W payload(const std::vector<T>&a){return W(a.capacity())*sizeof(T);}
static void room(W z,U cap){if(z>cap||z>SIZE_MAX)throw std::length_error("odds actual named working capacity");}
static Tick tick(QI x){W z=x<0?W(-(x+1))+1:W(x);return {U(z),U(z>>64),U(x<0)};}
static void addQI(QI&a,QI b){QI z;if(__builtin_add_overflow(a,b,&z))throw std::length_error("odds signed tick extent");a=z;}
static void addcount(QI&a,QI b,U n,bool minus=false){
 QI z;if(__builtin_mul_overflow(b,QI(n),&z))throw std::length_error("odds tick multiplicity");
 if(minus){QI w;if(__builtin_sub_overflow(a,z,&w))throw std::length_error("odds tick difference");a=w;}else addQI(a,z);
}
static R complement(R q){R a=one();return kr({sub_pos(a.lo,q.hi,false),sub_pos(a.hi,q.lo,true)});}
static R point(Scalar s){return {s,s};}
static void validateRate(const Rate&r){
 R z=kr(r.value),d=kr(r.delta);if(!z.lo.m||r.sign>2)throw std::invalid_argument("actual positive odds rate");
 if(!r.sign){
  if(cmpS(z.lo,one().lo)||cmpS(z.hi,one().hi)||d.hi.m)throw std::invalid_argument("actual neutral odds code");
 }else if(!d.lo.m||r.sign==1&&cmpS(z.hi,one().hi)<=0||r.sign==2&&cmpS(z.lo,one().lo)>=0)
  throw std::invalid_argument("actual odds direction/difference");
 // Exact r and delta relation is independently decoded rational CP contract.
}
static R denom(const Rate&r,R q){
 if(!r.sign)return one();
 if(r.sign==1)return kp(one(),kt(r.delta,q));
 return kp(r.value,kt(r.delta,complement(q)));
}
static R predict(const Rate&r,R q){
 if(!q.hi.m)return {};if(!r.sign)return q;
 return frozen_context::proper(divR(kt(r.value,q),denom(r,q)));
}
struct ClockGuard{
 Clock::time_point start;double budget;
 ClockGuard(double x):start(Clock::now()),budget(x){if(!std::isfinite(x)||x<=0)throw std::invalid_argument("odds deadline");}
 void check()const{frozen_context::timecheck(start,budget);}
 double elapsed_now()const{return elapsed(start);}
};
struct Source{
 const Input&x;ClockGuard&T;Stats&S0;U stride;
 Source(const Input&v,ClockGuard&t,Stats&s):x(v),T(t),S0(s){
  if(x.N>SIZE_MAX/sizeof(R)||x.N>SIZE_MAX/sizeof(uint32_t)||x.docs>=SIZE_MAX/sizeof(U)||
     x.nb>=SIZE_MAX/sizeof(U)||!x.leaves||x.leaves>UINT32_MAX||!x.groups||x.groups>UINT32_MAX||
     x.sparse>1||x.npos>x.N||!x.sparse&&x.npos||x.sparse&&x.npos&&!aligned(x.pos,alignof(U))||
     x.N&&(!x.raw||!aligned(x.q,alignof(R))||!aligned(x.leaf,alignof(uint32_t)))||
     !aligned(x.off,alignof(U))||!aligned(x.mask,alignof(U))||x.nb&&!aligned(x.breaks,alignof(U))||
     !aligned(x.map,alignof(uint32_t))||x.off[0]||x.off[x.docs]!=x.N)
   throw std::invalid_argument("odds actual source packet");
  W p=W(x.nb+1)*3;if(p>UINT64_MAX||p*x.leaves>SIZE_MAX/sizeof(uint32_t))throw std::length_error("odds public map extent");stride=U(p);
  U n=0;for(U j=0;j<4;j++)n+=__builtin_popcountll(x.mask[j]);if(!n||n==256)throw std::invalid_argument("odds actual proper mask");
  for(U j=0;j<x.docs;j++){T.check();if(x.off[j]>x.off[j+1])throw std::invalid_argument("odds document framing");}
  for(U j=0;j<x.nb;j++){T.check();if(!x.breaks[j]||j&&x.breaks[j-1]>=x.breaks[j])throw std::invalid_argument("actual positive warmup breakpoints");}
  for(U j=0;j<x.leaves*stride;j++){T.check();if(x.map[j]>=x.groups)throw std::invalid_argument("odds actual group map");}
  S0.requested=x.N;S0.groups=x.groups;
 }
 bool inside(unsigned c)const{return (x.mask[c>>6]>>(c&63))&1;}
 U group(U i,U a)const{
  U leaf=x.leaf[i];if(leaf>=x.leaves)throw std::invalid_argument("actual public leaf");
  U phase=x.nb?U(std::upper_bound(x.breaks,x.breaks+x.nb,i-a)-x.breaks):0;
  U prev=i==a?2:U(inside(x.raw[i-1]));return x.map[leaf*stride+phase*3+prev];
 }
 template<class F>void walk(F&&f){
  U d=0,last=0,n=x.sparse?x.npos:x.N;
  for(U j=0;j<n;j++){
   T.check();U i=x.sparse?x.pos[j]:j;
   if(i>=x.N||j&&i<=last)throw std::invalid_argument("actual ordered distinct source support");
   last=i;while(d<x.docs&&i>=x.off[d+1])++d;
   if(d>=x.docs||i<x.off[d])throw std::invalid_argument("actual source doc cut");
   U g=group(i,x.off[d]);S0.visited=addU(S0.visited);
   if(g){R q=frozen_context::proper(x.q[i]);f(g,q,inside(x.raw[i]));S0.active=addU(S0.active);}
  }
  S0.docs=x.docs;
 }
};
struct Profile{
 U G=0,cap=0;std::vector<Row>rows;std::vector<Rec>records;std::vector<U>off;
 U named=0;Stats prep{};
 Profile(const Input&x,U memory,double seconds):G(x.groups),cap(memory){
  ClockGuard T(seconds);Source S(x,T,prep);U H=x.sparse?x.npos:x.N;
  W need=sizeof(Profile)+W(G)*(sizeof(Row)+sizeof(U))+sizeof(U)+W(2)*H*sizeof(Rec);
  room(need,cap);rows.resize(G);off.assign(G+1,0);records.reserve(size_t(2*H));
  W actual=sizeof(Profile)+payload(rows)+payload(off)+payload(records);room(actual,cap);named=checked(actual);
  prep.prepare_seconds=T.elapsed_now();auto t=Clock::now();
  S.walk([&](U g,R q,bool y){
   auto&r=rows[g];r.n=addU(r.n);r.y=addU(r.y,y);
   records.push_back({2*g,q.lo.m,q.lo.m?q.lo.e:0,1});records.push_back({2*g+1,q.hi.m,q.hi.m?q.hi.e:0,1});
  });
  prep.scan_seconds=elapsed(t);T.check();prep.records=records.size();
  auto order=[](const Rec&a,const Rec&b){return a.key!=b.key?a.key<b.key:a.e!=b.e?a.e<b.e:a.m<b.m;};
  std::sort(records.begin(),records.end(),order);T.check();U j=0;
  for(U i=0;i<records.size();i++){
   T.check();auto r=records[i];
   if(j&&r.key==records[j-1].key&&r.e==records[j-1].e&&r.m==records[j-1].m)records[j-1].n=addU(records[j-1].n,r.n);
   else records[j++]=r;
  }
  records.resize(j);U k=0;for(U g=0;g<G;g++){off[g]=k;while(k<j&&records[k].key/2==g)++k;}off[G]=k;
  if(k!=j)throw std::logic_error("actual grouped q extent");
  prep.unique=j;prep.named=named;prep.profile=1;prep.complete=1;prep.seconds=T.elapsed_now();
 }
};
static void scores_init(Score*result,U M){for(U i=0;i<M;i++)result[i]={};}
static void actual_rate_table(const Rate*A,U M,U G,ClockGuard&T){
 if(!M||!G||W(M)*G>SIZE_MAX/sizeof(Rate)||!aligned(A,alignof(Rate)))throw std::invalid_argument("actual odds rate bank");
 for(U j=0;j<M*G;j++){T.check();validateRate(A[j]);if(j%G==0&&A[j].sign)throw std::invalid_argument("actual group zero must be neutral");}
}
}
extern "C" void* public_odds_prepare(const public_odds_native::Input*in,uint64_t cap,double sec,public_odds_native::Stats*out){
 using namespace public_odds_native;if(!out)return nullptr;*out={};auto t=Clock::now();
 try{if(!in||!cap)throw std::invalid_argument("actual odds profile admission");auto P=std::make_unique<Profile>(*in,cap,sec);*out=P->prep;return P.release();}
 catch(const std::length_error&){out->reason=2;}catch(const std::bad_alloc&){out->reason=2;}catch(...){out->reason=1;}
 out->seconds=elapsed(t);return nullptr;
}
extern "C" void public_odds_close(void*p){delete static_cast<public_odds_native::Profile*>(p);}
extern "C" int public_odds_rows(void*p,public_odds_native::Row*out,uint64_t G){
 using namespace public_odds_native;if(!p||!out)return 1;auto&P=*static_cast<Profile*>(p);if(G!=P.G)return 1;
 std::copy_n(P.rows.data(),G,out);return 0;
}
extern "C" int public_odds_profile_score(void*p,const public_odds_native::Rate*A,uint64_t M,public_odds_native::Score*out,
 public_odds_native::R32*pred,uint64_t cap,unsigned bits,double sec,public_odds_native::Stats*stats){
 using namespace public_odds_native;using namespace ncl_online;
 if(!stats)return 1;public_odds_native::Stats S0;auto t=Clock::now();
 try{
  if(!p||!cap||!aligned(out,alignof(public_odds_native::Score))||bits<2||bits>55)throw std::invalid_argument("actual grouped odds score");
  auto&P=*static_cast<Profile*>(p);U G=P.G;ClockGuard T(sec);actual_rate_table(A,M,G,T);
  W MG=W(M)*G;if(pred&&(!aligned(pred,alignof(R))||MG>SIZE_MAX/sizeof(R)))throw std::invalid_argument("actual grouped expected counts");
  W need=W(P.named)+W(M)*2*sizeof(QI)+(pred?2*MG*sizeof(R):0);room(need,cap);
  std::vector<QI>lo(M),hi(M);std::vector<R>PL(pred?size_t(MG):0),PH(pred?size_t(MG):0);
  W named=W(P.named)+payload(lo)+payload(hi)+payload(PL)+payload(PH);room(named,cap);S0.named=checked(named);
  S0.requested=P.prep.requested;S0.visited=P.prep.visited;S0.active=P.prep.active;S0.docs=P.prep.docs;S0.groups=G;
  S0.models=M;S0.profile=1;S0.records=P.prep.records;S0.unique=P.prep.unique;
  std::vector<frozen_context::LogSlot>empty;frozen_context::Score tel;frozen_context::Log log(bits,empty,tel);
  auto now=Clock::now();S0.prepare_seconds=elapsed(t);
  for(U m=0;m<M;m++)for(U g=1;g<G;g++){
   T.check();auto&r=A[m*G+g];auto n=P.rows[g];if(!n.n||!r.sign&&!pred)continue;
   if(r.sign&&n.y){
    auto q=log.interval(r.value);addcount(lo[m],q.first,n.y);addcount(hi[m],q.second,n.y);
   }
   for(U i=P.off[g];i<P.off[g+1];i++){
    T.check();auto z=P.records[i];unsigned side=z.key&1;R q=point({z.m,z.e});
    if(r.sign){
     auto v=log.interval(denom(r,q));bool lower=r.sign==1?side==1:side==0;
     if(lower)addcount(lo[m],v.second,z.n,true);else addcount(hi[m],v.first,z.n,true);
     S0.rate_evals=addU(S0.rate_evals);
    }
    if(pred){R a=km(predict(r,q),z.n);auto&v=side?PH[m*G+g]:PL[m*G+g];v=kp(v,a);}
   }
  }
  T.check();for(U m=0;m<M;m++)out[m]={tick(lo[m]),tick(hi[m])};
  if(pred)for(U j=0;j<U(MG);j++)pred[j]=kr({PL[j].lo,PH[j].hi});
  S0.log_calls=tel.log_calls;S0.log_hits=tel.log_hits;S0.score_seconds=elapsed(now);S0.complete=1;
 }catch(const std::length_error&){S0.reason=2;}catch(const std::bad_alloc&){S0.reason=2;}catch(...){S0.reason=1;}
 S0.seconds=elapsed(t);*stats=S0;return 0;
}
extern "C" int public_odds_direct(const public_odds_native::Input*in,const public_odds_native::Rate*A,uint64_t M,
 public_odds_native::Score*out,public_odds_native::R32*pred,public_odds_native::Row*counts,uint64_t cap,unsigned bits,double sec,public_odds_native::Stats*stats){
 using namespace public_odds_native;using namespace ncl_online;
 if(!stats)return 1;public_odds_native::Stats S0;auto t=Clock::now();
 try{
  if(!in||!cap||!aligned(out,alignof(public_odds_native::Score))||!aligned(counts,alignof(Row))||bits<2||bits>55)throw std::invalid_argument("actual direct odds score");
  ClockGuard T(sec);public_odds_native::Source S(*in,T,S0);U G=in->groups;actual_rate_table(A,M,G,T);W MG=W(M)*G;
  if(pred&&(!aligned(pred,alignof(R))||MG>SIZE_MAX/sizeof(R)))throw std::invalid_argument("actual odds expected count extent");
  room(W(M)*2*sizeof(QI),cap);std::vector<QI>lo(M),hi(M);S0.named=checked(payload(lo)+payload(hi));room(S0.named,cap);S0.models=M;
  std::fill_n(counts,G,Row{});if(pred)std::fill_n(pred,size_t(MG),R{});
  std::vector<frozen_context::LogSlot>empty;frozen_context::Score tel;frozen_context::Log log(bits,empty,tel);
  S0.prepare_seconds=elapsed(t);auto now=Clock::now();
  S.walk([&](U g,R q,bool y){
   counts[g].n=addU(counts[g].n);counts[g].y=addU(counts[g].y,y);
   for(U m=0;m<M;m++){
    T.check();auto&r=A[m*G+g];
    if(r.sign){auto z=log.interval(denom(r,q));addcount(lo[m],z.second,1,true);addcount(hi[m],z.first,1,true);S0.rate_evals=addU(S0.rate_evals);}
    if(pred){R v=kr({predict(r,point(q.lo)).lo,predict(r,point(q.hi)).hi});pred[m*G+g]=kp(pred[m*G+g],v);}
   }
  });
  S0.scan_seconds=elapsed(now);now=Clock::now();
  for(U m=0;m<M;m++)for(U g=1;g<G;g++){T.check();auto&r=A[m*G+g];U n=counts[g].y;if(r.sign&&n){auto z=log.interval(r.value);addcount(lo[m],z.first,n);addcount(hi[m],z.second,n);}}
  T.check();for(U m=0;m<M;m++)out[m]={tick(lo[m]),tick(hi[m])};
  S0.log_calls=tel.log_calls;S0.log_hits=tel.log_hits;S0.score_seconds=elapsed(now);S0.complete=1;
 }catch(const std::length_error&){S0.reason=2;}catch(const std::bad_alloc&){S0.reason=2;}catch(...){S0.reason=1;}
 S0.seconds=elapsed(t);*stats=S0;return 0;
}

