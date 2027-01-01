// Exact deterministic LCP term DAG executor. Pure source schedule,
// labels/routes already bound by owner. No raw decoder/learner/GPU.
// Sparse table rows use lex tuples (no joint mixed-radix overflow).
#include <cstdint>
#include <cstddef>
#include <vector>
#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <new>
namespace lcpx {
using U=uint64_t;using J=uint32_t;using X=__uint128_t;
constexpr J NIL=UINT32_MAX;
struct Node{U first;J arity,type,sig,pad;};
struct Op{U inputFirst,keyFirst,rowFirst,rowCount,coordFirst,outdim;J arity,outtype,kind,def,coordCount,pad;};
struct Coord{U stride,radix;J arg,literal;};
struct Packet{
 const Node*node;U N;const J*args;U A;const U*dims;U T;
 const Op*op;U K;const J*inputs;U I;const J*keys;U XN;
 const J*values;U V;const Coord*coords;U C;const J*route;U R;
};
struct Change{J id,value;};
struct Stats{U complete=0,reason=0,visited=0,operations=0,changed=0,work=0,heap_peak=0,bank_entries=0;double seconds=0;};
static_assert(sizeof(Node)==24&&sizeof(Op)==72&&sizeof(Coord)==24&&sizeof(Packet)==144&&sizeof(Change)==8&&sizeof(Stats)==72,"actual LCP ABI");
using Clock=std::chrono::steady_clock;
void need(bool x){if(!x)throw std::invalid_argument("actual typed LCP packet");}
bool range(U a,U n,U z){return a<=z&&n<=z-a;}
template<class T> void extent(const T*p,U n){need((!n||p)&&X(n)*sizeof(T)<=SIZE_MAX);}
struct Work{
 U cap;double sec;Clock::time_point start;Stats&S;
 Work(U c,double s,Stats&z):cap(c),sec(s),start(Clock::now()),S(z){need(std::isfinite(s)&&s>0);}
 void charge(U n=1){if(n>cap-S.work)throw std::length_error("actual LCP work");S.work+=n;}
 double elapsed()const{return std::chrono::duration<double>(Clock::now()-start).count();}
 void time(){if(elapsed()>=sec)throw std::length_error("actual LCP deadline");}
};
void validate(const Packet&P,Work&W){
 need(P.N&&P.N<=UINT32_MAX&&P.K<=UINT32_MAX&&P.R<=UINT32_MAX&&P.T&&P.T<=UINT32_MAX);
 extent(P.node,P.N);extent(P.args,P.A);extent(P.dims,P.T);extent(P.op,P.K);extent(P.inputs,P.I);extent(P.keys,P.XN);extent(P.values,P.V);extent(P.coords,P.C);extent(P.route,P.R);
 for(U t=0;t<P.T;++t){W.charge();need(P.dims[t]&&P.dims[t]<=U(UINT32_MAX)+1);}
 for(U i=0;i<P.K;++i){
  W.time();W.charge();auto o=P.op[i];need(o.arity&&o.outtype<P.T&&o.outdim==P.dims[o.outtype]&&o.pad==0&&o.kind<=1&&range(o.inputFirst,o.arity,P.I));
  for(J j=0;j<o.arity;++j){W.charge();need(P.inputs[o.inputFirst+j]<P.T);}
  if(!o.kind){
    need(o.def<o.outdim&&!o.coordCount&&range(o.rowFirst,o.rowCount,P.V)&&X(o.rowCount)*o.arity<=UINT64_MAX&&range(o.keyFirst,o.rowCount*o.arity,P.XN));
    for(U r=0;r<o.rowCount;++r){
      W.charge();need(P.values[o.rowFirst+r]<o.outdim);int cmp=0;U a=o.keyFirst+r*o.arity;
      for(J j=0;j<o.arity;++j){
        W.charge();J x=P.keys[a+j];need(x<P.dims[P.inputs[o.inputFirst+j]]);
        if(r&&!cmp){W.charge();J y=P.keys[a-o.arity+j];cmp=(x>y)-(x<y);}
      }
      if(r)need(cmp>0);
    }
    W.S.bank_entries+=o.rowCount;
  }else{
    need(!o.rowCount&&range(o.coordFirst,o.coordCount,P.C));U dim=1;
    for(J j=0;j<o.coordCount;++j){
      W.charge();auto c=P.coords[o.coordFirst+j];need(c.radix&&X(dim)*c.radix<=o.outdim);
      if(c.arg==NIL)need(c.literal<c.radix);
      else need(c.arg<o.arity&&c.stride&&X(c.stride)*c.radix<=P.dims[P.inputs[o.inputFirst+c.arg]]);
      dim*=c.radix;
    }
    need(dim==o.outdim);W.S.bank_entries+=o.coordCount;
  }
 }
 // Route table actual complete public signature choices.
 for(U i=0;i<P.R;++i){W.charge();need(P.route[i]<P.K);}
}
template<class Get> J eval(const Packet&P,J i,J prior,Get&&get,Work&W){
 auto n=P.node[i];W.charge(1+U(n.arity));need(n.type<P.T&&n.pad==0&&range(n.first,n.arity,P.A));
 if(n.sig==NIL){need(!n.arity&&prior<P.dims[n.type]);return prior;}
 need(n.sig<P.R);auto o=P.op[P.route[n.sig]];need(o.arity==n.arity&&o.outtype==n.type);
 for(J j=0;j<n.arity;++j){J c=P.args[n.first+j];need(c<i&&P.node[c].type==P.inputs[o.inputFirst+j]&&get(c)<P.dims[P.node[c].type]);}
 ++W.S.operations;
 if(o.kind){
  U z=0;for(J j=0;j<o.coordCount;++j){W.charge();auto c=P.coords[o.coordFirst+j];
   U v=c.arg==NIL?c.literal:U(get(P.args[n.first+c.arg]))/c.stride%c.radix;z=z*c.radix+v;}
  need(z<o.outdim);return J(z);
 }
 auto cmp=[&](U r){U a=o.keyFirst+r*o.arity;for(J j=0;j<o.arity;++j){W.charge();J x=get(P.args[n.first+j]),y=P.keys[a+j];if(x!=y)return x<y?-1:1;}return 0;};
 U a=0,b=o.rowCount;
 while(a<b){W.charge();U r=a+(b-a)/2;int c=cmp(r);if(!c)return P.values[o.rowFirst+r];if(c<0)b=r;else a=r+1;}
 return o.def;
}
void full(const Packet&P,J prior,J*out,U count,Work&W){
 validate(P,W);extent(out,count);need(count==P.N);
 for(U i=0;i<P.N;++i){W.time();out[i]=eval(P,J(i),prior,[&](J j){return out[j];},W);++W.S.visited;}
}
unsigned heapbits(size_t n){return n?64-__builtin_clzll(U(n)):0;}
void dirty(const Packet&P,J prior,const J*base,const U*reverse,const J*cons,U NC,const J*seeds,U NS,
 U*marks,J*values,U epoch,Change*out,U cap,U hcap,Work&W){
 validate(P,W);extent(base,P.N);extent(reverse,P.N+1);extent(cons,NC);extent(seeds,NS);extent(marks,P.N);extent(values,P.N);extent(out,cap);
 need(epoch&&epoch<(U(1)<<62)&&hcap<=P.N&&cap<=P.N&&reverse[0]==0&&reverse[P.N]==NC);
 U tag=epoch<<2;std::vector<J> H;
 if(hcap>SIZE_MAX/sizeof(J))throw std::length_error("actual heap extent");H.reserve(size_t(hcap));
 if(H.capacity()>hcap)throw std::length_error("actual heap capacity");
 auto put=[&](J i){
   need(i<P.N);W.charge();
   if((marks[i]>>2)==epoch)return;
   if(H.size()==hcap)throw std::length_error("actual dirty heap cap");
   W.charge(1+heapbits(H.size()+1));marks[i]=tag|1;H.push_back(i);std::push_heap(H.begin(),H.end(),std::greater<J>());
   W.S.heap_peak=std::max(W.S.heap_peak,U(H.size()));
 };
 for(U i=0;i<NS;++i)put(seeds[i]);
 auto get=[&](J j){return marks[j]==(tag|3)?values[j]:base[j];};
 while(!H.empty()){
   W.time();W.charge(1+heapbits(H.size()));std::pop_heap(H.begin(),H.end(),std::greater<J>());J i=H.back();H.pop_back();
   J z=eval(P,i,prior,get,W);++W.S.visited;
   if(z==base[i]){marks[i]=tag|2;continue;}
   if(W.S.changed==cap)throw std::length_error("actual dirty change output cap");
   marks[i]=tag|3;values[i]=z;out[W.S.changed++]={i,z};
   U a=reverse[i],b=reverse[U(i)+1];need(a<=b&&b<=NC);
   for(U j=a;j<b;++j){W.charge();need(cons[j]>i);put(cons[j]);}
 }
}
void gather(const Node*node,U N,const U*dims,const U*offsets,U T,const J*colors,const J*event,U E,J*out,Work&W){
 extent(node,N);extent(dims,T);extent(offsets,T);extent(colors,N);extent(event,E);extent(out,E);
 U x=0;for(U t=0;t<T;++t){W.charge();need(dims[t]&&offsets[t]==x&&X(x)+dims[t]<=U(UINT32_MAX)+1);x+=dims[t];}
 for(U j=0;j<E;++j){W.time();W.charge();J i=event[j];need(i<N&&node[i].type<T&&colors[i]<dims[node[i].type]);out[j]=J(offsets[node[i].type]+colors[i]);++W.S.visited;}
}
int err()noexcept{try{throw;}catch(const std::length_error&){return 2;}catch(const std::bad_alloc&){return 3;}catch(...){return 1;}}
template<class F>int call(Stats*s,U work,double seconds,F&&f)noexcept{
 if(!s)return 1;Stats q{};auto t=Clock::now();
 try{Work W(work,seconds,q);f(W);W.time();q.complete=1;q.seconds=W.elapsed();*s=q;return 0;}
 catch(...){q.reason=err();q.seconds=std::chrono::duration<double>(Clock::now()-t).count();*s=q;return int(q.reason);}
}
}
extern "C"{
int lcp_full(const lcpx::Packet*p,uint32_t prior,uint32_t*out,uint64_t count,uint64_t work,double seconds,lcpx::Stats*s)noexcept{
 return lcpx::call(s,work,seconds,[&](lcpx::Work&W){lcpx::need(p);lcpx::full(*p,prior,out,count,W);});
}
int lcp_dirty(const lcpx::Packet*p,uint32_t prior,const uint32_t*base,const uint64_t*reverse,const uint32_t*cons,uint64_t nc,const uint32_t*seeds,uint64_t ns,
 uint64_t*marks,uint32_t*values,uint64_t epoch,lcpx::Change*out,uint64_t cap,uint64_t hcap,uint64_t work,double seconds,lcpx::Stats*s)noexcept{
 return lcpx::call(s,work,seconds,[&](lcpx::Work&W){lcpx::need(p);lcpx::dirty(*p,prior,base,reverse,cons,nc,seeds,ns,marks,values,epoch,out,cap,hcap,W);});
}
int lcp_gather(const lcpx::Node*n,uint64_t N,const uint64_t*dims,const uint64_t*offsets,uint64_t T,const uint32_t*c,const uint32_t*event,uint64_t E,uint32_t*out,uint64_t work,double seconds,lcpx::Stats*s)noexcept{
 return lcpx::call(s,work,seconds,[&](lcpx::Work&W){lcpx::gather(n,N,dims,offsets,T,c,event,E,out,W);});
}
}
