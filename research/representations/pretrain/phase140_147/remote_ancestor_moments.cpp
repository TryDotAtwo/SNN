// Exact directed neutral moments for the prior occurrence of each actual
// suffix-tree ancestor, excluding the immediate prior event. A source
// diagnostic only, no claim of full latent likelihood or generalization.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>
using I=__int128;using U=unsigned __int128;
struct Mean{int64_t lo,hi;};
struct Overlay{uint64_t i;Mean m;};
struct Wide{uint64_t lo;int64_t hi;};
struct Cell{uint64_t n;int64_t tl,th,pl,ph;Wide cl,ch;};
struct Acc{uint64_t n=0;int64_t tl=0,th=0,pl=0,ph=0;I cl=0,ch=0;};
struct Hit{uint64_t i=UINT64_MAX;Mean m{};uint8_t label=0;};
struct Last{Hit a,b;};
struct Stat{uint64_t rows=0,targets=0,pairs=0,missing=0,docs=0,overrides=0;};
static Wide pack(I z){U x=(U)z;return{uint64_t(x),int64_t(x>>64)};}
static void add(Acc& a,Mean t,Mean p){++a.n;a.tl+=t.lo;a.th+=t.hi;a.pl+=p.lo;a.ph+=p.hi;I v[]={I(t.lo)*p.lo,I(t.lo)*p.hi,I(t.hi)*p.lo,I(t.hi)*p.hi};a.cl+=*std::min_element(v,v+4);a.ch+=*std::max_element(v,v+4);}
extern "C" int remote_ancestor_moments(const uint8_t* raw,const uint32_t* leaf,const Mean* means,
  uint64_t N,const uint64_t* O,uint64_t docs,const uint8_t* mask,const Overlay* overlay,uint64_t K,
  const uint32_t* parent,const uint64_t* start,uint64_t V,uint64_t P,unsigned bits,Cell* out,Stat* stat) try {
 if(!raw||!leaf||!means||!O||!mask||!parent||!start||!out||!stat||!V||V>UINT32_MAX||!P||O[0]||O[docs]!=N||
   bits<2||bits>62||N>uint64_t(INT64_MAX)/(uint64_t(1)<<bits)||start[0]||start[V]!=P||parent[0]||P>SIZE_MAX/(6*sizeof(Acc)) || P>SIZE_MAX/(6*sizeof(Cell)))return 1;
 if(K&&!overlay)return 1;
 const int64_t S=int64_t(1)<<bits;
 for(uint64_t v=0;v<V;v++){if(v&&parent[v]>=v)return 1;uint64_t n=1;for(uint32_t k=v;k;k=parent[k])++n;if(start[v+1]-start[v]!=n)return 1;}
 for(uint64_t j=0;j<K;j++)if(overlay[j].i>=N||(j&&overlay[j-1].i>=overlay[j].i))return 1;
 std::vector<Acc>A(P*6);std::vector<Last>L(V);Stat s{};uint64_t u=0;
 auto group=[&](uint8_t y){return uint8_t((mask[y>>3]>>(y&7))&1);};
 auto valid=[&](Mean m){return m.lo>=-S&&m.hi<=S&&m.lo<=m.hi;};
 for(uint64_t d=0;d<docs;d++){
   if(O[d]>O[d+1]||O[d+1]>N)return 1;std::fill(L.begin(),L.end(),Last{});++s.docs;
   uint64_t a=O[d],b=O[d+1];
   for(uint64_t i=a;i<b;i++){
    uint32_t v=leaf[i];if(v>=V)return 2;Mean t=means[i];if(u<K&&overlay[u].i==i){t=overlay[u++].m;++s.overrides;}if(!valid(t))return 2;++s.rows;
    // First raw byte has no broad role. At all later positions its observed
    // role is a valid write. All read/write keys are public causal contexts.
    if(i==a)continue;
    if(i>=a+2)++s.targets;
    uint64_t id=start[v];
    for(uint32_t k=v;;k=parent[k],++id){
      auto& l=L[k];
      if(i>=a+2){
       uint8_t h=group(raw[i-1]);Hit p=l.a.i!=UINT64_MAX&&l.a.i<i-1?l.a:l.b;
       if(p.i==UINT64_MAX){add(A[id*6+3*h+2],t,{0,0});++s.missing;}
       else {if(p.i>=i-1)return 3;add(A[id*6+3*h+p.label],t,p.m);++s.pairs;}
      }
      l.b=l.a;l.a={i,t,group(raw[i])};
      if(!k)break;
    }
   }
 }
 if(u!=K)return 4;
 for(uint64_t i=0;i<6*P;i++){auto& a=A[i];out[i]={a.n,a.tl,a.th,a.pl,a.ph,pack(a.cl),pack(a.ch)};}
 *stat=s;return 0;
} catch (...) {return 5;}
