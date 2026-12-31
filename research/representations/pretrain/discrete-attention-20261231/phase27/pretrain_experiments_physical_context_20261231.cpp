#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using U8=uint8_t;using U32=uint32_t;using U64=uint64_t;
using Row=std::array<U8,255>;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point a){return std::chrono::duration<double>(Clock::now()-a).count();}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class V> size_t alloc(const V&v){return v.capacity()*sizeof(typename V::value_type);}
template<class V> size_t logical(const V&v){return v.size()*sizeof(typename V::value_type);}
struct Node{std::map<U8,U32> c;std::vector<std::pair<U8,U8>> r;U32 f=0,dep=0;Row q{};};
struct Plan{
 Row root,bos;std::vector<Node> a;std::vector<U32> cls,rep,rowid;std::vector<Row> rows;
 U32 start=0,bosid=0,steps=0;size_t comparisons=0,cert_cells=0;
 double parse_sec=0,min_sec=0;size_t temp_payload=0;
 U32 go(U32 u,U8 y)const{for(;;){auto i=a[u].c.find(y);if(i!=a[u].c.end())return i->second;if(!u)return 0;u=a[u].f;}}
 Plan(const U8*cp,size_t n){
  auto st=Clock::now();require(n>=263&&!std::memcmp(cp,"CGM1",4),"CGM1");size_t p=4;
  std::copy(cp+p,cp+p+255,root.begin());p+=255;for(auto x:root)require(x>0,"ticket");bos=root;
  auto byte=[&](){require(p<n,"truncated");return cp[p++];};
  U32 m=0;for(int i=0;i<4;i++)m|=U32(byte())<<(8*i);
  a.emplace_back();a[0].q=root;bool seenbos=false;
  for(U32 i=0;i<m;i++){
   U32 t=byte();if(t>=128)t=(t&127)|(U32(byte())<<7);
   U32 d=t/2;require(d<=255&&p+d<=n,"context");U32 u=0;
   for(U32 j=0;j<d;j++){U8 x=cp[p+d-1-j];auto it=a[u].c.find(x);
    if(it==a[u].c.end()){require(a.size()<std::numeric_limits<U32>::max(),"states");U32 v=U32(a.size()),dep=a[u].dep+1;a[u].c.emplace(x,v);a.emplace_back();a[v].dep=dep;u=v;}else u=it->second;}
   p+=d;U32 r=t%2?1:byte();require(r>0,"rows");require(d?!a[u].r.size():!seenbos,"duplicate context");std::array<bool,255>seen{};
   for(U32 j=0;j<r;j++){U8 k=byte(),q=byte();require(k<255&&q&&!seen[k],"row");seen[k]=true;if(d)a[u].r.emplace_back(k,q);else bos[k]=q;}
   if(!d)seenbos=true;
  }
  require(p==n,"trailing bytes");
  std::deque<U32> todo;for(auto [x,v]:a[0].c)todo.push_back(v);
  while(!todo.empty()){U32 v=todo.front();todo.pop_front();U32 f=a[v].f;a[v].q=a[f].q;for(auto [p,q]:a[v].r)a[v].q[p]=q;
   for(auto [x,w]:a[v].c){a[w].f=go(f,x);todo.push_back(w);}}
  parse_sec=seconds(st);st=Clock::now();
  std::map<Row,U32> initial;
  cls.resize(a.size());
  for(U32 i=0;i<a.size();i++){auto [it,newrow]=initial.emplace(a[i].q,U32(initial.size()));cls[i]=it->second;}
  U32 prior=U32(initial.size());
  for(;;){
   std::vector<U32> next(a.size()), representatives;std::unordered_map<U64,std::vector<U32>> dict;
   for(U32 u=0;u<a.size();u++){
    U64 h=1469598103934665603ULL;auto mix=[&](U32 v){h^=v;h*=1099511628211ULL;};mix(cls[u]);
    for(U32 x=0;x<256;x++)mix(cls[go(u,U8(x))]);
    auto& group=dict[h];U32 v;
    for(v=0;v<group.size();v++){U32 j=representatives[group[v]];if(cls[u]!=cls[j])continue;U32 x=0;
      for(;x<256;x++){comparisons++;if(cls[go(u,U8(x))]!=cls[go(j,U8(x))])break;}if(x==256)break;}
    if(v==group.size()){group.push_back(U32(representatives.size()));representatives.push_back(u);}
    next[u]=group[v];
   }
   cls.swap(next);steps++;U32 k=U32(representatives.size());rep=std::move(representatives);
   require(k>=prior,"nonrefinement");if(k==prior)break;prior=k;
  }
  start=cls[0];for(U32 u=0;u<a.size();u++)if(a[u].dep<a[rep[cls[u]]].dep)rep[cls[u]]=u;
  std::map<Row,U32> id;rowid.resize(rep.size());auto rid=[&](const Row&q){auto [it,fresh]=id.emplace(q,U32(rows.size()));if(fresh)rows.push_back(q);return it->second;};
  for(U32 i=0;i<rep.size();i++){rowid[i]=rid(a[rep[i]].q);}bosid=rid(bos);
  for(U32 u=0;u<a.size();u++){U32 r=rep[cls[u]];require(a[u].q==a[r].q,"quotient q");for(U32 x=0;x<256;x++){require(cls[go(u,U8(x))]==cls[go(r,U8(x))],"quotient go");cert_cells++;}}
  temp_payload=alloc(a)+alloc(cls)+alloc(rep)+alloc(rowid)+alloc(rows);
  // Node map dynamic allocations, hash buckets, work vectors are not included above.
  min_sec=seconds(st);
 }
};
struct Interface{
 virtual ~Interface(){};virtual void eval(const U8*,const U8*,size_t,U64*,U64*)=0;
 virtual void gen(U8*,const U8*,size_t,U64)=0;virtual std::string stats()const=0;
};
template<class I> struct Model:Interface{
 U32 S,R,start,bosid;int mode;Row root;std::vector<I> out,fail,edgeDst,denseGo;
 std::vector<U32> off,roff;std::vector<U8> sym,kind,rd,denseQ;
 std::vector<std::unique_ptr<I[]>> hotT;std::vector<std::unique_ptr<U8[]>> hotQ;
 std::vector<U32> debtT,debtQ,costT,costQ;size_t budget=0,hotBytes=0,baseBytes=0,requestedCap=0;
 size_t original=0,cert=0,steps=0,edges=0,tempPayload=0;double parseSec=0,minSec=0,layoutSec=0,checkSec=0,buySec=0;
 U64 nt=0,nq=0,wt=0,wq=0,ht=0,hq=0,bt=0,bq=0,blockedT=0,blockedQ=0;
 size_t payload()const{return sizeof(root)+logical(out)+logical(fail)+logical(edgeDst)+logical(denseGo)+logical(off)+logical(roff)+logical(sym)+logical(kind)+logical(rd)+logical(denseQ)+logical(hotT)+logical(hotQ)+logical(debtT)+logical(debtQ)+logical(costT)+logical(costQ)+hotBytes;}
 size_t resident()const{return sizeof(*this)+alloc(out)+alloc(fail)+alloc(edgeDst)+alloc(denseGo)+alloc(off)+alloc(roff)+alloc(sym)+alloc(kind)+alloc(rd)+alloc(denseQ)+alloc(hotT)+alloc(hotQ)+alloc(debtT)+alloc(debtQ)+alloc(costT)+alloc(costQ)+hotBytes;}
 I rawT(I u,U8 y,U64&work)const{
  for(;;){work++;for(U32 j=off[u];j<off[U32(u)+1];j++){work++;if(sym[j]==y)return edgeDst[j];if(sym[j]>y)break;}if(u==start)return I(start);u=fail[u];}
 }
 U8 rawQ(I r,U8 p,U64&work)const{
  work++;U32 j=roff[r],e=roff[U32(r)+1];
  if(kind[r]==2)return rd[j+p];
  if(kind[r]==1){U32 i=p>>3;U8 b=U8(1<<(p&7));work++;if(!(rd[j+i]&b))return root[p];
   U32 rank=0;U32 blocks=i/8;for(U32 k=0;k<blocks;k++){U64 m;std::memcpy(&m,&rd[j+8*k],8);rank+=std::popcount(m);work++;}
   for(U32 k=8*blocks;k<i;k++){rank+=std::popcount(rd[j+k]);work++;}
   rank+=std::popcount(U8(rd[j+i]&(b-1)));work++;return rd[j+32+rank];
  }
  for(;j<e;j+=2){work++;if(rd[j]==p)return rd[j+1];if(rd[j]>p)break;}return root[p];
 }
 I next(I u,U8 y){
  if(mode==0)return denseGo[size_t(u)*256+y];
  if(mode==2&&hotT[u]){ht++;return hotT[u][y];}
  U64 w=0;I d=rawT(u,y,w);
  if(mode==2){nt++;wt+=w;if(costT[u]&&w>1){debtT[u]+=w-1;if(debtT[u]>=costT[u]){
    if(resident()+256*sizeof(I)<=budget){auto b=Clock::now();auto v=std::make_unique<I[]>(256);for(U32 x=0;x<256;x++){U64 z=0;v[x]=rawT(u,U8(x),z);}hotT[u]=std::move(v);hotBytes+=256*sizeof(I);bt++;buySec+=seconds(b);}
    else{blockedT++;costT[u]=0;}
  }}}
  return d;
 }
 U8 qval(I r,U8 p){
  if(mode==0)return denseQ[size_t(r)*255+p];
  if(mode==2&&hotQ[r]){hq++;return hotQ[r][p];}
  U64 w=0;U8 q=rawQ(r,p,w);
  if(mode==2){nq++;wq+=w;if(costQ[r]&&w>1){debtQ[r]+=w-1;if(debtQ[r]>=costQ[r]){
    if(resident()+255<=budget){auto b=Clock::now();auto v=std::make_unique<U8[]>(255);for(U32 x=0;x<255;x++){U64 z=0;v[x]=rawQ(r,U8(x),z);}hotQ[r]=std::move(v);hotBytes+=255;bq++;buySec+=seconds(b);}
    else{blockedQ++;costQ[r]=0;}
  }}}
  return q;
 }
 Model(const Plan&P,int m,size_t cap):S(U32(P.rep.size())),R(U32(P.rows.size())),start(P.start),bosid(P.bosid),mode(m),root(P.root),requestedCap(cap),original(P.a.size()),cert(P.cert_cells),steps(P.steps),tempPayload(P.temp_payload),parseSec(P.parse_sec),minSec(P.min_sec){
  auto st=Clock::now();out.reserve(S);for(auto x:P.rowid)out.push_back(I(x));
  if(mode==0){
   denseGo.resize(size_t(S)*256);denseQ.resize(size_t(R)*255);
   for(U32 u=0;u<S;u++)for(U32 x=0;x<256;x++)denseGo[size_t(u)*256+x]=I(P.cls[P.go(P.rep[u],U8(x))]);
   for(U32 r=0;r<R;r++)std::copy(P.rows[r].begin(),P.rows[r].end(),denseQ.begin()+size_t(r)*255);
  }else{
   fail.resize(S);off.reserve(size_t(S)+1);off.push_back(0);
   for(U32 u=0;u<S;u++){
    U32 j=P.rep[u];I f=I(P.cls[P.a[j].f]);fail[u]=f;
    if(u!=start)require(P.a[P.rep[f]].dep<P.a[j].dep,"strict fail depth");
    for(auto [x,v]:P.a[j].c){I d=I(P.cls[v]);I fallback=u==start?I(start):I(P.cls[P.go(P.a[j].f,x)]);if(d==fallback)continue;sym.push_back(x);edgeDst.push_back(d);}
    require(sym.size()<=std::numeric_limits<U32>::max(),"edges");off.push_back(U32(sym.size()));
   }
   edges=sym.size();sym.shrink_to_fit();edgeDst.shrink_to_fit();
   kind.reserve(R);roff.reserve(size_t(R)+1);roff.push_back(0);
   for(auto&q:P.rows){
    U32 s=0;for(U32 p=0;p<255;p++)s+=q[p]!=root[p];
    if(2*s<=32+s&&2*s<=255){kind.push_back(0);for(U32 p=0;p<255;p++)if(q[p]!=root[p]){rd.push_back(U8(p));rd.push_back(q[p]);}}
    else if(32+s<=255){kind.push_back(1);size_t b=rd.size();rd.resize(b+32,0);for(U32 p=0;p<255;p++)if(q[p]!=root[p]){rd[b+(p>>3)]|=U8(1<<(p&7));rd.push_back(q[p]);}}
    else{kind.push_back(2);rd.insert(rd.end(),q.begin(),q.end());}
    require(rd.size()<=std::numeric_limits<U32>::max(),"row pool");roff.push_back(U32(rd.size()));
   }
   rd.shrink_to_fit();
   baseBytes=resident();
   if(mode==2){
    // Exact current compact allocation sets a transparent memory-relative budget.
    require(baseBytes<=std::numeric_limits<size_t>::max()/2,"budget");budget=cap?cap:2*baseBytes;
    size_t meta=size_t(S)*(sizeof(std::unique_ptr<I[]>)+2*sizeof(U32))+size_t(R)*(sizeof(std::unique_ptr<U8[]>)+2*sizeof(U32));
    if(baseBytes+meta>budget)mode=1;else{
     hotT.resize(S);hotQ.resize(R);debtT.resize(S);debtQ.resize(R);costT.resize(S);costQ.resize(R);
     for(U32 u=0;u<S;u++){U64 w=256;for(U32 x=0;x<256;x++)rawT(I(u),U8(x),w);require(w<=std::numeric_limits<U32>::max()-65792,"work bound");costT[u]=U32(w);}
     for(U32 r=0;r<R;r++){U64 w=255;for(U32 p=0;p<255;p++)rawQ(I(r),U8(p),w);require(w<=std::numeric_limits<U32>::max()-256,"work bound");costQ[r]=U32(w);}
     require(resident()<=budget,"actual allocator capacity");
    }
   }
  }
  if(cap){require(resident()<=cap,"memory cap");}layoutSec=seconds(st);st=Clock::now();
  for(U32 u=0;u<S;u++)for(U32 x=0;x<256;x++){U64 w=0;I actual=mode==0?denseGo[size_t(u)*256+x]:rawT(I(u),U8(x),w);require(actual==I(P.cls[P.go(P.rep[u],U8(x))]),"compact transition");}
  for(U32 r=0;r<R;r++)for(U32 p=0;p<255;p++){U64 w=0;U8 actual=mode==0?denseQ[size_t(r)*255+p]:rawQ(I(r),U8(p),w);require(actual==P.rows[r][p],"compact row");}
  checkSec=seconds(st);
 }
 void eval(const U8*d,const U8*pos,size_t n,U64*v,U64*cnt)override{
  I state=I(start);if(cnt)std::fill(cnt,cnt+256,U64(0));
  for(size_t i=0;i<n;i++){
   bool first=pos[i]==0;if(first)state=I(start);I r=first?I(bosid):out[state];U8 y=d[i];U32 h=1;U64 z=1;
   for(int j=7;j>=0;j--){U32 b=(y>>j)&1;U8 q=qval(r,U8(h-1));U32 u=b?q:256-q;z*=u;if(cnt)cnt[u]++;h=2*h+b;}
   if(v){v[i]=z;}state=next(state,y);
  }
 }
 void gen(U8*d,const U8*pos,size_t n,U64 seed)override{
  require(seed!=0,"seed");I state=I(start);
  for(size_t i=0;i<n;i++){
   bool first=pos[i]==0;if(first)state=I(start);I r=first?I(bosid):out[state];U32 h=1;
   for(int j=7;j>=0;j--){U8 q=qval(r,U8(h-1));seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;h=2*h+((seed&255)<q);}
   U8 y=U8(h-256);d[i]=y;state=next(state,y);
  }
 }
 std::string stats()const override{
  std::array<U32,3>k{};for(U8 x:kind)k[x]++;
  char b[1800];std::snprintf(b,sizeof b,"{\"mode\":%d,\"id_bytes\":%zu,\"original_states\":%zu,\"states\":%u,\"rows\":%u,\"edges\":%zu,\"row_list\":%u,\"row_bitmap\":%u,\"row_dense\":%u,\"payload_bytes\":%zu,\"resident_capacity_bytes\":%zu,\"compact_base_bytes\":%zu,\"requested_cap\":%zu,\"adaptive_budget\":%zu,\"hot_bytes\":%zu,\"compiler_temp_lower_bytes\":%zu,\"cert_original_cells\":%zu,\"refinements\":%zu,\"parse_sec\":%.9g,\"min_sec\":%.9g,\"layout_sec\":%.9g,\"check_sec\":%.9g,\"buy_sec\":%.9g,\"cold_t\":%llu,\"cold_q\":%llu,\"cold_t_work\":%llu,\"cold_q_work\":%llu,\"hot_t\":%llu,\"hot_q\":%llu,\"bought_t\":%llu,\"bought_q\":%llu,\"blocked_t\":%llu,\"blocked_q\":%llu}",mode,sizeof(I),original,S,R,edges,k[0],k[1],k[2],payload(),resident(),baseBytes,requestedCap,budget,hotBytes,tempPayload,cert,steps,parseSec,minSec,layoutSec,checkSec,buySec,(unsigned long long)nt,(unsigned long long)nq,(unsigned long long)wt,(unsigned long long)wq,(unsigned long long)ht,(unsigned long long)hq,(unsigned long long)bt,(unsigned long long)bq,(unsigned long long)blockedT,(unsigned long long)blockedQ);return b;
 }
};
thread_local std::string error;
extern "C" {
 const char* pm_error(){return error.c_str();}
 Interface* pm_create(const U8*cp,size_t n,int mode,size_t cap){
  try{require(mode>=0&&mode<=2,"mode");Plan P(cp,n);if(P.rep.size()<=65536&&P.rows.size()<=65536)return new Model<uint16_t>(P,mode,cap);return new Model<U32>(P,mode,cap);}catch(const std::exception&e){error=e.what();return nullptr;}
 }
 void pm_destroy(Interface*p){delete p;}
 int pm_eval(Interface*p,const U8*d,const U8*pos,size_t n,U64*v,U64*c){try{p->eval(d,pos,n,v,c);return 0;}catch(const std::exception&e){error=e.what();return -1;}}
 int pm_gen(Interface*p,U8*d,const U8*pos,size_t n,U64 seed){try{p->gen(d,pos,n,seed);return 0;}catch(const std::exception&e){error=e.what();return -1;}}
 size_t pm_stats(Interface*p,char*b,size_t n){auto s=p->stats();if(b&&n>s.size())std::memcpy(b,s.c_str(),s.size()+1);return s.size()+1;}
}
