// Exact source-only byte marker end-position index.
// Sparse suffix automaton, optional declared reset separators, directed
// nonnegative endpoint tariff sums and fixed eligible-length threshold queries.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <stdexcept>
#include <limits>
#include <memory>
#include <array>
using U=uint64_t;using UI=uint32_t;using W=__uint128_t;
static constexpr UI NIL=UINT32_MAX;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct Refuse:std::runtime_error{using std::runtime_error::runtime_error;};
static void checktime(Clock::time_point t,double sec){if(sec>=0&&elapsed(t)>=sec)throw Refuse("marker deadline");}
static U checked(W v){if(v>UINT64_MAX)throw Refuse("marker resource width");return U(v);}
struct MStats{U raw_bytes=0,augmented=0,states=0,transitions=0,valid_classes=0,named_peak=0,named_retained=0;double seconds=0;};
struct MInfo{U state=0,link=0,minlen=0,maxlen=0,representative_end=0,count=0,owner_count=0,weight_lo=0,weight_hi=0;};
struct MQuery{U state,length;};
struct MThreshold{U count=0,weight_lo=0,weight_hi=0;};
static_assert(sizeof(MStats)==64 && sizeof(MInfo)==72 && sizeof(MQuery)==16 && sizeof(MThreshold)==24);
struct State{UI len=0,link=NIL,first_end=0,first_run=0,head=NIL,terminal=0,begin=0,end=0,owner_count=0;};
struct Arc{UI to,next;uint16_t symbol,pad=0;};
struct Index{
 U N=0,M=0,cap=0;Clock::time_point start;double seconds;
 std::vector<State>S;std::vector<Arc>A;std::vector<UI>ends,owner;std::vector<W>weights;
 UI last=0;MStats stats;
 U payload()const{return checked(W(S.capacity())*sizeof(State)+W(A.capacity())*sizeof(Arc)+W(ends.capacity()+owner.capacity())*sizeof(UI)+W(weights.capacity())*sizeof(W));}
 void admit(W bytes){if(bytes>cap||bytes>SIZE_MAX)throw Refuse("marker named memory");stats.named_peak=std::max(stats.named_peak,checked(bytes));}
 template<class T>void grow(std::vector<T>&v,U need,U maximum){
  if(need<=v.capacity())return;if(need>maximum||need>SIZE_MAX/sizeof(T))throw Refuse("marker vector width");
  U z=std::min<U>(maximum,std::max<U>(need,v.capacity()?2*U(v.capacity()):1));
  W base=W(payload())-W(v.capacity())*sizeof(T);
  if(base+W(z)*sizeof(T)>cap)z=need;
  admit(base+W(z)*sizeof(T));v.reserve(size_t(z));admit(payload());
 }
 UI state(State s){grow(S,S.size()+1,2*M+1);UI i=UI(S.size());S.push_back(s);return i;}
 UI arc(UI from,uint16_t c,UI to){grow(A,A.size()+1,3*M+1);UI i=UI(A.size());A.push_back({to,S[from].head,c,0});S[from].head=i;return i;}
 UI find(UI from,uint16_t c)const{for(UI j=S[from].head;j!=NIL;j=A[j].next)if(A[j].symbol==c)return j;return NIL;}
 UI query(const void*data,U n)const{
  if(!n||!data)return NIL;const auto*p=static_cast<const uint8_t*>(data);UI v=0;
  for(U i=0;i<n;i++){UI a=find(v,p[i]);if(a==NIL)return NIL;v=A[a].to;}return v;
 }
 void extend(uint16_t c,UI end,UI run){
  State z;z.len=S[last].len+1;z.first_end=end;z.first_run=run;z.terminal=end;
  UI cur=state(z),p=last,t=NIL;
  while(p!=NIL&&(t=find(p,c))==NIL){arc(p,c,cur);p=S[p].link;}
  if(p==NIL)S[cur].link=0;
  else{
   UI q=A[t].to;
   if(S[p].len+1==S[q].len)S[cur].link=q;
   else{
    State x=S[q];x.len=S[p].len+1;x.head=NIL;x.terminal=0;x.begin=x.end=x.owner_count=0;
    UI clone=state(x);
    for(UI e=S[q].head;e!=NIL;){Arc v=A[e];arc(clone,v.symbol,v.to);e=v.next;}
    while(p!=NIL&&(t=find(p,c))!=NIL&&A[t].to==q){A[t].to=clone;p=S[p].link;}
    S[q].link=S[cur].link=clone;
   }
  }last=cur;
 }
 U minlen(UI v)const{return v?U(S[S[v].link].len)+1:0;}
 U maxlen(UI v)const{return std::min<U>(S[v].len,S[v].first_run);}
 bool valid(UI v)const{return v&&minlen(v)<=maxlen(v);}
 MInfo info(UI v)const{
  if(v>=S.size()||!valid(v))throw Refuse("marker class");
  const auto&s=S[v];W w=weights[s.end]-weights[s.begin];
  return {v,s.link,minlen(v),maxlen(v),s.first_end,U(s.end-s.begin),s.owner_count,U(w),U(w>>64)};
 }
 Index(const void*data,U n,const UI*reset,U nr,const U*tariff,U tn,U memory,double sec):
  N(n),M(checked(W(n)+nr)),cap(memory),start(Clock::now()),seconds(sec){
  if((n&&!data)||(nr&&!reset)||(tariff?tn!=n+1:tn!=0)||W(3)*M+1>=NIL||n>=NIL)throw Refuse("marker input ABI");
  for(U j=0;j<nr;j++)if(!reset[j]||reset[j]>=n||(j&&reset[j]<=reset[j-1]))throw Refuse("declared reset order");
  const uint8_t*p=static_cast<const uint8_t*>(data);state(State{});U j=0;UI run=0;
  for(U i=0;i<n;i++){
   checktime(start,seconds);
   if(j<nr&&reset[j]==i){extend(256,0,0);run=0;++j;}
   ++run;extend(p[i],UI(i+1),run);
  }
  const U V=S.size();
  // Build link-tree DFS interval in the raw-prefix-terminal order.
  // The interval stores only actual byte endpoints, not reset separators.
  // Temporary adjacency + iterative DFS stack named separately.
  grow(ends,N,N);grow(owner,N+1,N+1);owner.assign(N+1,0);grow(weights,N+1,N+1);
  W scratch=W(V)*(2*sizeof(UI)+sizeof(std::array<UI,3>));
  admit(W(payload())+scratch);
  std::vector<UI>child(V,NIL),next(V,NIL);
  for(UI v=1;v<V;v++){UI a=S[v].link;if(a>=V)throw Refuse("suffix link");next[v]=child[a];child[a]=v;}
  std::vector<std::array<UI,3>>stack;stack.reserve(size_t(V));admit(W(payload())+W(child.capacity()+next.capacity())*sizeof(UI)+W(stack.capacity())*sizeof(std::array<UI,3>));
  auto enter=[&](UI v,UI own){
   if(valid(v))own=v;
   S[v].begin=UI(ends.size());if(S[v].terminal){ends.push_back(S[v].terminal);owner[S[v].terminal]=own;++S[own].owner_count;}
   stack.push_back({v,child[v],own});
  };
  enter(0,0);
  while(!stack.empty()){
   checktime(start,seconds);auto &z=stack.back();
   if(z[1]==NIL){S[z[0]].end=UI(ends.size());stack.pop_back();}
   else{UI u=z[1],own=z[2];z[1]=next[u];enter(u,own);}
  }
  if(ends.size()!=N)throw Refuse("prefix endpoints conservation");
  weights.push_back(0);for(UI e:ends)weights.push_back(weights.back()+(tariff?tariff[e]:0));
  U ng=0;for(UI v=1;v<V;v++)if(valid(v)){if(S[v].begin>=S[v].end)throw Refuse("nonempty marker class");++ng;}
  stats.raw_bytes=N;stats.augmented=M;stats.states=V;stats.transitions=A.size();stats.valid_classes=ng;stats.named_retained=payload();stats.seconds=elapsed(start);
 }
};
static U varuint_bytes(U x){U n=1;while(x>=128){x>>=7;++n;}return n;}
extern "C" void* midx_prepare(const void*data,U n,const UI*reset,U nr,const U*tariff,U tn,U memory,double seconds,MStats*out,int*rc)noexcept{
 try{if(!out||!rc)return nullptr;*rc=2;auto z=std::make_unique<Index>(data,n,reset,nr,tariff,tn,memory,seconds);*out=z->stats;*rc=0;return z.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void midx_free(void*h)noexcept{delete static_cast<Index*>(h);}
extern "C" U midx_lookup(void*h,const void*p,U n)noexcept{
 try{if(!h)return UINT64_MAX;auto&a=*static_cast<Index*>(h);UI v=a.query(p,n);return v==NIL?UINT64_MAX:v;}
 catch(...){return UINT64_MAX;}
}
extern "C" int midx_info(void*h,U v,MInfo*out)noexcept{
 try{if(!h||!out||v>=NIL)return 2;*out=static_cast<Index*>(h)->info(UI(v));return 0;}catch(...){return 2;}
}
extern "C" int midx_owners(void*h,UI*out,U n)noexcept{
 try{if(!h||!out)return 2;auto&a=*static_cast<Index*>(h);if(n!=a.N+1)return 2;std::memcpy(out,a.owner.data(),size_t(n)*sizeof(UI));return 0;}catch(...){return 2;}
}
extern "C" int midx_ends(void*h,U v,U start,UI*out,U cap,U*written)noexcept{
 try{
  if(!h||!written||v>=NIL||(cap&&!out))return 2;auto&a=*static_cast<Index*>(h);auto z=a.info(UI(v));
  if(start>z.count)return 2;U n=std::min(cap,z.count-start);auto&s=a.S[v];
  if(n)std::memcpy(out,a.ends.data()+s.begin+start,size_t(n)*sizeof(UI));*written=n;return 0;
 }catch(...){return 2;}
}
// Stream the entire class menu without materializing marker bytes. Optional
// certified support screen uses exact nonnegative endpoint weights, strict
// target and actual literal varuint-length field fee + proved other min bytes.
extern "C" int midx_scan(void*h,U first,U last,U min_count,int screen,U price,U other,U threshold_lo,U threshold_hi,MInfo*out,U cap,U*next,U*written,U*count_filtered,U*bound_excluded,double sec)noexcept{
 try{
  if(!h||!next||!written||!count_filtered||!bound_excluded||!cap||!out)return 2;auto&a=*static_cast<Index*>(h);auto t=Clock::now();
  if(first>last||last>a.S.size())return 2;U n=0,x=0,y=0,v=first;W threshold=(W(threshold_hi)<<64)|threshold_lo;
  while(v<last&&n<cap){
   checktime(t,sec);if(!a.valid(UI(v))){++v;continue;}auto z=a.info(UI(v++));
   if(z.count<min_count){++x;continue;}
   if(screen){
    W w=(W(z.weight_hi)<<64)|z.weight_lo;
    W fee=W(other)+z.minlen+varuint_bytes(z.minlen);
    // w - price*fee > threshold, without overflowing multiplication.
    if(w<=threshold||(price&&fee>(w-threshold-1)/price)){++y;continue;}
   }out[n++]=z;
  }*next=v;*written=n;*count_filtered=x;*bound_excluded=y;return 0;
 }catch(...){return 2;}
}
// Fixed source-derived allowed maximum match length at each endpoint.
// Offline decreasing threshold Fenwick in suffix-link DFS occurrence order.
extern "C" int midx_threshold(void*h,const UI*allowed,U an,const MQuery*Q,U qn,MThreshold*out,U memory,double sec,U*named)noexcept{
 try{
  if(!h||!allowed||(qn&&(!Q||!out))||!named)return 2;auto&a=*static_cast<Index*>(h);auto t=Clock::now();
  if(an!=a.N+1||qn>=NIL)return 2;
  for(U j=0;j<qn;j++){if(Q[j].state>=NIL)return 2;auto z=a.info(UI(Q[j].state));if(Q[j].length<z.minlen||Q[j].length>z.maxlen)return 2;}
  W z=W(a.N)*sizeof(UI)+W(qn)*sizeof(UI)+W(a.N+1)*(sizeof(W)+sizeof(U));
  if(z>memory||z>SIZE_MAX)return 2;*named=checked(z);
  std::vector<UI>P(a.N),J(qn);std::iota(P.begin(),P.end(),0);std::iota(J.begin(),J.end(),0);
  std::sort(P.begin(),P.end(),[&](UI i,UI j){return allowed[a.ends[i]]>allowed[a.ends[j]];});
  std::sort(J.begin(),J.end(),[&](UI i,UI j){return Q[i].length>Q[j].length;});
  std::vector<W>w(a.N+1);std::vector<U>c(a.N+1);
  auto add=[&](U p,W v){for(++p;p<=a.N;p+=p&-p){w[p]+=v;++c[p];}};
  auto sum=[&](U p){W v=0;U k=0;for(;p;p-=p&-p){v+=w[p];k+=c[p];}return std::pair<W,U>(v,k);};
  U j=0;
  for(UI i:J){
   checktime(t,sec);
   while(j<a.N&&allowed[a.ends[P[j]]]>=Q[i].length){U p=P[j++];add(p,a.weights[p+1]-a.weights[p]);}
   const auto&s=a.S[Q[i].state];auto x=sum(s.end),y=sum(s.begin);W v=x.first-y.first;
   out[i]={x.second-y.second,U(v),U(v>>64)};
  }return 0;
 }catch(...){return 2;}
}
