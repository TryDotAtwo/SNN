// Exact directed all-use centered interaction for an arbitrary causal
// one-parent observed-role graph. Actual parent schedule and semantic
// group IDs supplied by caller, no raw/old observer/model access.
// Shared affine binary readout r_t=z_t(a_g+b_g z_p). Neutral observed
// signs independent. Unique pair supports cannot couple distinct
// one-parent rewards, so singleton centered incidence yields exact
// sibling and chain covariance without reward-pair enumeration.
// Directed common integer grids, no floating score authority.
#include <algorithm>
#include <array>
#include <gmpxx.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>
using cpp_int=mpz_class;
using i128=__int128_t;
using u128=__uint128_t;
using Clock=std::chrono::steady_clock;
constexpr uint32_t OFF=UINT32_MAX,MISSING=UINT32_MAX-1;
struct W256{uint64_t word[4];int64_t sign;};
struct Stats{
 uint64_t requested=0,visited=0,docs=0,active=0,present=0,missing=0,inactive=0,
 parents=0,groups=0,sibling_groups=0,chain_groups=0,max_parent_groups=0,
 sparse_k=0,emitted=0,edge_bytes=0,named_peak=0,complete=0;
 double seconds=0;
};
using Emit=int(*)(void*,uint32_t,uint32_t,uint32_t,const W256*,const W256*);
template<class I>struct Box{I lo=0,hi=0;};
using B128=Box<i128>;using Big=Box<cpp_int>;
static cpp_int widen(i128 x){
 bool neg=x<0;u128 y=neg?u128(-(x+1))+1:u128(x);
 cpp_int z=uint64_t(y>>64);z<<=64;z+=uint64_t(y);if(neg)z=-z;return z;
}
static B128 mul64(B128 a,B128 b){
 std::array<i128,4> z{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
 auto v=std::minmax_element(z.begin(),z.end());return {*v.first,*v.second};
}
static B128 square(B128 a){
 auto x=a.lo*a.lo,y=a.hi*a.hi;return {a.lo<=0&&a.hi>=0?i128(0):std::min(x,y),std::max(x,y)};
}
static Big mulbig(const Big&a,const Big&b){
 std::array<cpp_int,4> z{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
 auto v=std::minmax_element(z.begin(),z.end());return {*v.first,*v.second};
}
static Big big(B128 a){return {widen(a.lo),widen(a.hi)};}
static Big times(Big a,cpp_int z){
 if(z<0)return {a.hi*z,a.lo*z};return {a.lo*z,a.hi*z};
}
static void add(B128&a,B128 b){a.lo+=b.lo;a.hi+=b.hi;}
static void add(Big&a,const Big&b){a.lo+=b.lo;a.hi+=b.hi;}
static W256 pack(cpp_int x){
 W256 q{};q.sign=x<0?-1:x>0?1:0;if(x<0)x=-x;
 const cpp_int mask=(cpp_int(1)<<64)-1;
 for(auto &v:q.word){cpp_int z=x&mask;v=uint64_t(z.get_ui());x>>=64;}
 if(x!=0)throw std::overflow_error("actual output limb capacity");return q;
}
struct Cap:std::runtime_error{using runtime_error::runtime_error;};
struct Edge{uint32_t p,g,t;};
struct Agg{uint32_t g;uint64_t n;B128 s,q;};
struct Run {
 const uint32_t*parent;const int64_t*mean;const uint32_t*group;
 uint64_t N,S,G,record_cap,memory;bool missing_bias;
 Clock::time_point end,start;Stats&st;
 std::vector<B128> D0,D1,P,V0,V1,V2;std::vector<uint64_t> NG;std::vector<Edge> E;uint64_t agg_bytes=0;
 std::map<std::pair<uint32_t,uint32_t>,Big> K;
 Run(const uint32_t*p,const int64_t*m,const uint32_t*g,uint64_t n,uint64_t s,uint64_t ng,
     bool bias,uint64_t rc,uint64_t mem,double seconds,Stats&stats):
 parent(p),mean(m),group(g),N(n),S(s),G(ng),record_cap(rc),memory(mem),missing_bias(bias),
 end(Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds))),
 start(Clock::now()),st(stats){}
 void time(){if(Clock::now()>=end)throw Cap("actual deadline");}
 uint32_t grp(uint32_t t)const{uint32_t g=group?group[t]:0;if(g>=G)throw std::invalid_argument("actual group ID");return g;}
 B128 m(uint32_t t)const{auto l=mean[2ull*t],h=mean[2ull*t+1];if(l>h||i128(l)<-i128(S)||i128(h)>i128(S))throw std::invalid_argument("actual mean interval");return {l,h};}
 B128 var(uint32_t t)const{auto x=square(m(t));i128 s=i128(S)*S;return {s-x.hi,s-x.lo};}
 bool active(uint32_t t)const{return parent[t]<MISSING||(missing_bias&&parent[t]==MISSING);}
 void named(uint64_t extra=0){
   // Known vector payload + named sparse records (not allocator/RSS).
   // Four 256-bit directed endpoints fit ≤128 limbs bytes per
   // arithmetic record under admitted source growth bound.
   const uint64_t r=sizeof(std::pair<uint32_t,uint32_t>)+sizeof(Big)+128;
   cpp_int z=cpp_int(E.capacity())*sizeof(Edge)+cpp_int(D0.capacity()+D1.capacity()+P.capacity()+V0.capacity()+V1.capacity()+V2.capacity())*sizeof(B128)+cpp_int(NG.capacity())*sizeof(uint64_t)+cpp_int(K.size())*r+agg_bytes+extra;
   if(z>memory)throw Cap("actual named memory cap");
   st.named_peak=std::max(st.named_peak,uint64_t(z.get_ui()));
 }
 void put(uint32_t a,uint32_t b,Big x){
   if(x.lo==0&&x.hi==0)return;if(a>b)std::swap(a,b);
   auto key=std::make_pair(a,b);auto it=K.find(key);
   if(it==K.end()){
     if(K.size()>=record_cap)throw Cap("actual sparse interaction record cap");
     named(sizeof(std::pair<uint32_t,uint32_t>)+sizeof(Big)+128);
     K.emplace(key,std::move(x));
   }else add(it->second,x);
 }
 void scan(const uint64_t*O,uint64_t docs){
   // Source N*S signed64 sum and N*S² signed128 sum, plus squared
   // group sums, must fit exact selected fixed integer arithmetic.
   cpp_int ns=cpp_int(N)*S,ns2=ns*S;
   if(ns>std::numeric_limits<int64_t>::max()||ns*ns> (cpp_int(1)<<126)||ns2>(cpp_int(1)<<126))
      throw Cap("actual fixed integer aggregate extent");
   cpp_int total=cpp_int(2)*N*N*S*S*S*S;
   if(total>=(cpp_int(1)<<255))throw Cap("actual output common wide interval extent");
   if(cpp_int(G)*(6*sizeof(B128)+sizeof(uint64_t))>memory)throw Cap("actual cold/curvature row payload");
   D0.resize(G);D1.resize(G);P.resize(G);V0.resize(G);V1.resize(G);V2.resize(G);NG.resize(G);named();
   if(O[0]!=0||O[docs]!=N)throw std::invalid_argument("actual document extent");
   for(uint64_t d=0;d<docs;++d){
      if(O[d]>O[d+1]||O[d+1]>N)throw std::invalid_argument("actual chronological doc offsets");
      for(uint64_t t=O[d];t<O[d+1];++t){
         time();++st.visited;auto mt=m(uint32_t(t));uint32_t p=parent[t];
         if(p==OFF){++st.inactive;continue;}
         if(p==MISSING){++st.missing;if(!missing_bias)continue;}
         else {if(p<O[d]||p>=t)throw std::invalid_argument("actual strictly earlier same-doc parent");++st.present;}
         ++st.active;auto g=grp(uint32_t(t));++NG[g];add(D0[g],mt);
         auto qt=square(mt);add(V0[g],qt);
         if(p<MISSING){
             auto mp=m(p);add(P[g],mp);add(D1[g],mul64(mt,mp));
             // Detached mean square: mu_t²(a+b mu_p)².
             // Round nonnegative squares outward to the SAME source
             // scale S before products. All V fields scale S², exact
             // directed enclosure, no >128-bit per-event product.
             auto qp=square(mp);
             B128 T{qt.lo/S,(qt.hi+S-1)/S},Q{qp.lo/S,(qp.hi+S-1)/S};
             add(V1[g],mul64(T,mp));add(V2[g],mul64(T,Q));
         }
      }
      ++st.docs;
   }
   if(st.visited!=N||st.present+st.missing+st.inactive!=N)throw std::logic_error("actual source extent");
   cpp_int bytes=cpp_int(st.present)*sizeof(Edge);
   if(bytes>memory)throw Cap("actual selected edge payload");
   named(uint64_t(bytes.get_ui()));E.reserve(st.present);named();
   for(uint64_t t=0;t<N;++t){time();uint32_t p=parent[t];if(p<MISSING)E.push_back({p,grp(uint32_t(t)),uint32_t(t)});}
   if(E.size()!=st.present)throw std::logic_error("actual selected edge extent");
   st.edge_bytes=E.capacity()*sizeof(Edge);time();
   // Sorting actual sparse selected edges avoids allocating per-parent
   // wide fields over all raw positions. Indivisible std::sort wall
   // checked before/after; caller hard watchdog remains authority.
   std::sort(E.begin(),E.end(),[](const Edge&a,const Edge&b){return a.p!=b.p?a.p<b.p:a.g!=b.g?a.g<b.g:a.t<b.t;});time();
 }
 void interactions(){
   std::vector<Agg> A;size_t i=0;
   while(i<E.size()){
      time();uint32_t p=E[i].p;A.clear();++st.parents;
      while(i<E.size()&&E[i].p==p){
         uint32_t g=E[i].g;Agg a{g,0,{},{}};
         while(i<E.size()&&E[i].p==p&&E[i].g==g){
            time();auto z=m(E[i].t);add(a.s,z);add(a.q,square(z));++a.n;++i;
         }
         // Actual per-parent group count, no arbitrary group cutoff.
         if(A.size()==A.capacity()){
             uint64_t want=std::min<uint64_t>(G,std::max<uint64_t>(1,2*A.capacity()));
             if(want<=A.size())throw std::logic_error("actual per-parent distinct groups");
             named(want*sizeof(Agg));A.reserve(want);agg_bytes=A.capacity()*sizeof(Agg);named();
         }
         A.push_back(a);
      }
      st.max_parent_groups=std::max<uint64_t>(st.max_parent_groups,A.size());
      Big v=big(var(p));if(v.hi==0)continue;
      for(size_t j=0;j<A.size();++j){
         time();const auto&a=A[j];uint32_t b=2*a.g+1;
         // Sibling covariance coefficient per unordered pair,
         // common K numerator denominator 2*S^4.
         if(a.n>1){auto s=square(a.s);B128 z{s.lo-a.q.hi,s.hi-a.q.lo};put(b,b,mulbig(v,big(z)));++st.sibling_groups;}
         for(size_t k=j+1;k<A.size();++k){
            time();const auto&d=A[k];put(b,2*d.g+1,times(mulbig(v,big(mul64(a.s,d.s))),2));++st.sibling_groups;
         }
      }
      // Chain: p itself is an active emitted reward; its target
      // centered coefficient is a_g0+b_g0*mu_parent[p].
      if(active(p)){
         uint32_t g=grp(p);uint32_t q=parent[p];
         for(const auto&a:A){
            time();Big z=mulbig(v,big(a.s));
            put(2*g,2*a.g+1,times(z,cpp_int(2)*S));
            if(q<MISSING)put(2*g+1,2*a.g+1,times(mulbig(z,big(m(q))),2));
            ++st.chain_groups;
         }
      }
      named();
   }
   st.sparse_k=K.size();st.groups=G;
 }
 void emit(void*ctx,Emit cb){
   auto send=[&](uint32_t kind,uint32_t a,uint32_t b,Big x){
     time();auto l=pack(x.lo),h=pack(x.hi);
     if(cb(ctx,kind,a,b,&l,&h))throw Cap("actual output consumer refusal");++st.emitted;
   };
   for(uint32_t g=0;g<G;++g){send(0,g,0,big(D0[g]));send(1,g,0,big(D1[g]));send(3,g,0,big(P[g]));send(4,g,0,big({i128(NG[g]),i128(NG[g])}));send(5,g,0,big(V0[g]));send(6,g,0,big(V1[g]));send(7,g,0,big(V2[g]));}
   for(auto const&x:K)send(2,x.first.first,x.first.second,x.second);
 }
};
extern "C" int persistent_remote_interaction(
 const uint32_t*parent,const int64_t*means,const uint32_t*groups,uint64_t N,
 const uint64_t*offsets,uint64_t docs,uint64_t group_count,uint64_t scale,
 int missing_bias,uint64_t record_cap,uint64_t memory,double seconds,
 void*ctx,Emit emit,Stats*stats){
 if(!stats)return 1;*stats=Stats{};stats->requested=N;const auto t=Clock::now();
 int rc=0;
 try{
   if((N&&(!parent||!means))||!offsets||!emit||N>=MISSING||!group_count||group_count>UINT32_MAX/2||!scale||scale>uint64_t(INT64_MAX)||!memory||!record_cap||!std::isfinite(seconds)||seconds<=0||(missing_bias!=0&&missing_bias!=1))throw std::invalid_argument("actual native input contract");
   Run R(parent,means,groups,N,scale,group_count,missing_bias,record_cap,memory,seconds,*stats);
   R.scan(offsets,docs);R.interactions();R.emit(ctx,emit);stats->complete=1;
 }catch(const Cap&){rc=2;}catch(const std::bad_alloc&){rc=2;}catch(const std::overflow_error&){rc=2;}catch(...){rc=1;}
 stats->seconds=std::chrono::duration<double>(Clock::now()-t).count();return rc;
}
