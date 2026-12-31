// Exact recent-endpoint snapshot batch for suffix-link Euler intervals.
// No SAM construction, no raw/history access. One immutable prefix packet.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <limits>
#include <chrono>
#include <utility>
#include <cstddef>
namespace kat_batch {
using U=uint64_t;using UI=uint32_t;using W=__uint128_t;
using Clock=std::chrono::steady_clock;
struct SBState{U open,close,total;};
struct SBQuery{UI state,m;U r;};
struct SBOut{U count,total;};
struct SBStats{
 U route=0,bytes=0,recent=0,states=0,queries=0,levels=0,sort_comparisons=0,sort_moves=0,
   binary_queries=0,direct_visits=0,slice_visits=0,wavelet_updates=0,wavelet_queries=0,
   named_peak=0,proxy_direct=0,proxy_sorted=0,proxy_wavelet=0;
 double prepare_seconds=0,query_seconds=0,total_seconds=0;
};
static_assert(sizeof(SBState)==24&&sizeof(SBQuery)==16&&sizeof(SBOut)==16&&sizeof(SBStats)==160);
static U checked(W x){if(x>UINT64_MAX)throw std::overflow_error("snapshot width");return U(x);}
static U sat(W x){return x>UINT64_MAX?UINT64_MAX:U(x);}
static double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
static void checktime(Clock::time_point t,double budget){if(!(budget>0)||seconds(t)>budget)throw std::length_error("snapshot deadline");}
static U bits(U x){return x?64-__builtin_clzll(x):0;}
static void inc(U&x,U a=1){x=checked(W(x)+a);}
struct Record{U rank;UI age,pad=0;};
struct Slice{UI lo,hi;};
static_assert(sizeof(Record)==16&&sizeof(Slice)==8);
struct Tail{U n=0,sum=0;};
struct Cut{U a,b,k;};
static Cut cut(U t,U K,const SBQuery&q){
 if(q.m>t||!q.r||q.r>K)throw std::invalid_argument("snapshot causal query");
 U f=q.m>=K-q.r?q.m-(K-q.r):0,retired=t>=K?t-K:0;
 if(f<retired)throw std::invalid_argument("snapshot older than retained endpoint cut");
 return {t-q.m,t-f,K-q.r+1};
}
static SBOut finish(const SBState&s,const SBQuery&q,Cut c,U n,Tail a,Tail b){
 if(n>s.total||b.n>a.n||a.n>n||b.sum>a.sum)throw std::runtime_error("snapshot endpoint consistency");
 U old=s.total-n,count=checked(W(old)+a.n),near=a.n-b.n;
 W x=W(c.k)*(old+b.n)+W(a.sum-b.sum)+near,y=W(c.a)*near;
 if(x<y||count>q.m)throw std::runtime_error("snapshot count/age invariant");
 U z=checked(x-y);if(z<count)throw std::runtime_error("snapshot weighted count");
 return {count,z};
}
// Exact stable merge, named comparison and movement counts. Equal ranks
// are malformed: actual Euler terminal markers are distinct.
static void sort_records(std::vector<Record>&a,SBStats&st,Clock::time_point t,double budget){
 U n=a.size();std::vector<Record>b(n);
 for(U h=1;h<n;h*=2){
  for(U i=0;i<n;i+=2*h){if((i&65535)==0)checktime(t,budget);
   U j=i,k=std::min(i+h,n),m=k,end=std::min(i+2*h,n),p=i;
   while(j<m&&k<end){inc(st.sort_comparisons);b[p++]=a[j].rank<=a[k].rank?a[j++]:a[k++];}
   while(j<m)b[p++]=a[j++];while(k<end)b[p++]=a[k++];inc(st.sort_moves,end-i);
  }
  a.swap(b);checktime(t,budget);
 }
 for(U i=1;i<n;i++)if(a[i-1].rank==a[i].rank)throw std::invalid_argument("distinct Euler terminal ranks");
}
static UI lower(const std::vector<Record>&a,U x){return UI(std::lower_bound(a.begin(),a.end(),x,[](const Record&r,U x){return r.rank<x;})-a.begin());}
struct Wavelet{
 U n,B;std::vector<UI>pc,zero;std::vector<U>ps;
 Wavelet(const std::vector<Record>&r,U b,SBStats&st,Clock::time_point start,double budget):
  n(r.size()),B(b),pc(size_t(W(B)*(n+1))),zero(B),ps(size_t(W(B)*(n+1))){
  std::vector<UI>a(n),z(n);for(U i=0;i<n;i++)a[i]=r[i].age;
  for(U k=0;k<B;k++){
   U bit=B-k-1,o=k*(n+1);
   for(U i=0;i<n;i++){if((i&65535)==0)checktime(start,budget);bool yes=(a[i]>>bit)&1;pc[o+i+1]=pc[o+i]+yes;ps[o+i+1]=ps[o+i]+(yes?a[i]:0);}
   zero[k]=UI(n-pc[o+n]);U lo=0,hi=zero[k];
   for(U i=0;i<n;i++){if((i&65535)==0)checktime(start,budget);UI v=a[i];if((v>>bit)&1)z[hi++]=v;else z[lo++]=v;}
   a.swap(z);inc(st.wavelet_updates,2*n);checktime(start,budget);
  }
 }
 Tail tail(Slice s,U a,SBStats&st)const{
  if(a>=n||s.lo==s.hi)return {};
  U l=s.lo,h=s.hi;Tail z;
  for(U k=0;k<B&&l<h;k++){
   U bit=B-k-1,o=k*(n+1),p=pc[o+l],q=pc[o+h];
   if((a>>bit)&1){l=zero[k]+p;h=zero[k]+q;}
   else {z.n+=q-p;z.sum+=ps[o+h]-ps[o+l];l-=p;h-=q;}
   inc(st.wavelet_queries);
  }
  z.n+=h-l;z.sum=checked(W(z.sum)+W(h-l)*a);return z;
 }
};
static SBStats run(U t,U K,const U*ranks,U R,const SBState*state,U V,const SBQuery*q,U Q,
 U memory,double budget,int route,SBOut*out){
 auto start=Clock::now();if(t>UINT32_MAX||!K||R!=std::min(t,K)||R&&!ranks||V&&!state||Q&&(!q||!out)||V>UINT32_MAX||route<0||route>3)throw std::invalid_argument("snapshot batch ABI");
 SBStats st;st.bytes=t;st.recent=R;st.states=V;st.queries=Q;st.levels=bits(R?R-1:0);
 U B=st.levels,lb=bits(R),R1=R+1;
 W base=W(R)*sizeof(U)+W(V)*sizeof(SBState)+W(Q)*(sizeof(SBQuery)+sizeof(SBOut));
 W sortmem=base+W(R)*2*sizeof(Record)+W(V)*sizeof(Slice);
 W wavmem=sortmem+W(R)*2*sizeof(UI)+W(B)*((W(R)+1)*(sizeof(UI)+sizeof(U))+sizeof(UI));
 if(base>memory||base>SIZE_MAX)throw std::length_error("snapshot input/output named payload");
 W direct=W(Q)*R,sortwork=W(2)*R*B+W(2)*V*lb,slice_upper=0;
 for(U v=0;v<V;v++){if((v&65535)==0)checktime(start,budget);if(state[v].open>=state[v].close||state[v].total>t)throw std::invalid_argument("snapshot Euler interval");}
 for(U i=0;i<Q;i++){
  if(q[i].state>=V)throw std::invalid_argument("snapshot state ID");cut(t,K,q[i]);auto&s=state[q[i].state];slice_upper+=std::min({R,s.total,s.close-s.open});
  if((i&65535)==0)checktime(start,budget);
 }
 W sorted=sortwork+slice_upper,wave=sortwork+W(2)*R*B+W(2)*Q*B;
 st.proxy_direct=sat(direct);st.proxy_sorted=sat(sorted);st.proxy_wavelet=sat(wave);
 if(!Q){st.named_peak=checked(base);st.total_seconds=seconds(start);return st;}
 bool sf=sortmem<=memory&&sortmem<=SIZE_MAX,wf=wavmem<=memory&&wavmem<=SIZE_MAX;
 int chosen=route;
 if(!chosen){chosen=1;W best=direct;if(sf&&sorted<best){chosen=2;best=sorted;}if(wf&&wave<best)chosen=3;}
 if(chosen==2&&!sf||chosen==3&&!wf)throw std::length_error("snapshot forced route payload");
 if(chosen==1){
  st.route=1;st.named_peak=checked(base);st.prepare_seconds=seconds(start);auto begin=Clock::now();
  for(U i=0;i<Q;i++){
   auto z=q[i];auto&s=state[z.state];Cut c=cut(t,K,z);U n=0;Tail a,b;
   // Distinct chronological terminal ranks are an external SAM packet
   // invariant (the sorted routes additionally validate it).
   for(U j=0;j<R;j++){if((j&65535)==0)checktime(start,budget);if(s.open<=ranks[j]&&ranks[j]<s.close){n++;if(j>=c.a){a.n++;a.sum+=j;}if(j>=c.b){b.n++;b.sum+=j;}}}
   inc(st.direct_visits,R);out[i]=finish(s,z,c,n,a,b);checktime(start,budget);
  }
  st.query_seconds=seconds(begin);st.total_seconds=seconds(start);return st;
 }
 // Sunk prep reused by both sorted alternatives; choose remaining exact
 // named visits from actual interval occupancy, not an assumed density.
 std::vector<Record>a(R);for(U j=0;j<R;j++)a[j]={ranks[j],UI(j),0};sort_records(a,st,start,budget);
 std::vector<Slice>slices(V);for(U j=0;j<V;j++){
  if((j&65535)==0)checktime(start,budget);slices[j]={lower(a,state[j].open),lower(a,state[j].close)};inc(st.binary_queries,2);
  if(U(slices[j].hi)-slices[j].lo>state[j].total)throw std::runtime_error("snapshot subtree count");
 }
 W visits=0;for(U j=0;j<Q;j++){auto s=slices[q[j].state];visits+=s.hi-s.lo;}
 if(!route)chosen=wf&&W(2)*R*B+W(2)*Q*B<visits?3:2;
 st.route=chosen;st.named_peak=checked(chosen==3?wavmem:sortmem);
 if(chosen==2){
  st.prepare_seconds=seconds(start);auto begin=Clock::now();
  for(U j=0;j<Q;j++){
   auto z=q[j];auto s=slices[z.state];auto c=cut(t,K,z);Tail x,y;
   for(U i=s.lo;i<s.hi;i++){if((i&65535)==0)checktime(start,budget);U v=a[i].age;if(v>=c.a){x.n++;x.sum+=v;}if(v>=c.b){y.n++;y.sum+=v;}}
   inc(st.slice_visits,s.hi-s.lo);out[j]=finish(state[z.state],z,c,s.hi-s.lo,x,y);checktime(start,budget);
  }st.query_seconds=seconds(begin);
 }else{
  Wavelet m(a,B,st,start,budget);st.prepare_seconds=seconds(start);auto begin=Clock::now();
  for(U j=0;j<Q;j++){
   auto z=q[j];auto s=slices[z.state];auto c=cut(t,K,z);auto x=m.tail(s,c.a,st),y=m.tail(s,c.b,st);
   out[j]=finish(state[z.state],z,c,s.hi-s.lo,x,y);checktime(start,budget);
  }st.query_seconds=seconds(begin);
 }
 st.total_seconds=seconds(start);return st;
}
extern "C" int sam_snapshot_batch(U t,U K,const U*ranks,U R,const SBState*state,U V,const SBQuery*q,U Q,U memory,double budget,int route,SBOut*out,SBStats*stats)noexcept{
 try{if(!stats)return 1;*stats=run(t,K,ranks,R,state,V,q,Q,memory,budget,route,out);return 0;}catch(...){return 2;}
}
} // namespace kat_batch
