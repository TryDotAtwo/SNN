// Exact directed public odds derivative moments on the same actual strict
// remote causal ancestor geometry. No DGR probability replay.
#include <cstdint>
#include <vector>
#include <algorithm>
using U=unsigned __int128;
struct Mass{uint64_t lm;int64_t le;uint64_t hm;int64_t he;};
struct Grid{int64_t lo,hi;};
struct Overlay{uint64_t i;Grid q;};
struct Cell{uint64_t n=0;int64_t dl=0,dh=0,vl=0,vh=0;};
struct Last{uint64_t a=UINT64_MAX,b=UINT64_MAX;};
struct Stat{uint64_t rows=0,targets=0,pairs=0,missing=0,docs=0,overrides=0;};
static bool grid(uint64_t m,int64_t e,unsigned bits,bool ceil,int64_t& z){
 if(!m){z=0;return true;}
 const uint64_t S=uint64_t(1)<<bits;
 if(e>=0){if(m!=1||e!=0)return false;z=S;return true;}
 if(e>=-63 && m>(uint64_t(1)<<unsigned(-e)))return false;
 int64_t k=e+int64_t(bits);
 uint64_t v;
 if(k>=0){if(k>=64||m>S>>k)return false;v=m<<k;}
 else if(k<=-64)v=ceil?1:0;
 else {unsigned j=unsigned(-k);v=(m>>j)+(ceil&&(m&((uint64_t(1)<<j)-1))!=0);}
 if(v>S)return false;z=v;return true;
}
extern "C" int remote_hard_moments(const uint8_t* raw,const uint32_t* leaf,const Mass* q,
  uint64_t N,const uint64_t* O,uint64_t docs,const uint8_t* mask,const Overlay* overlay,uint64_t K,
  const uint32_t* parent,const uint64_t* start,uint64_t V,uint64_t P,unsigned bits,Cell* out,Stat* stat) try {
 if(!raw||!leaf||!q||!O||!mask||!parent||!start||!out||!stat||!V||V>UINT32_MAX||!P||O[0]||O[docs]!=N||
   bits<2||bits>62||N>uint64_t(INT64_MAX)/(uint64_t(1)<<bits)||start[0]||start[V]!=P||parent[0]||P>SIZE_MAX/(6*sizeof(Cell)))return 1;
 if(K&&!overlay)return 1;
 const int64_t S=int64_t(1)<<bits;
 for(uint64_t v=0;v<V;v++){if(v&&parent[v]>=v)return 1;uint64_t n=1;for(uint32_t k=v;k;k=parent[k])++n;if(start[v+1]-start[v]!=n)return 1;}
 for(uint64_t j=0;j<K;j++)if(overlay[j].i>=N||(j&&overlay[j-1].i>=overlay[j].i))return 1;
 std::vector<Last>L(V);Stat s{};uint64_t u=0;
 auto group=[&](uint8_t y){return uint8_t((mask[y>>3]>>(y&7))&1);};
 auto variance=[&](int64_t p){return U(p)*U(S-p);};
 for(uint64_t d=0;d<docs;d++){
   if(O[d]>O[d+1]||O[d+1]>N)return 1;std::fill(L.begin(),L.end(),Last{});++s.docs;
   uint64_t a=O[d],b=O[d+1];
   for(uint64_t i=a;i<b;i++){
    uint32_t v=leaf[i];if(v>=V)return 2;Grid p;
    if(u<K&&overlay[u].i==i){p=overlay[u++].q;++s.overrides;}
    else if(!grid(q[i].lm,q[i].le,bits,false,p.lo)||!grid(q[i].hm,q[i].he,bits,true,p.hi))return 2;
    if(p.lo<0||p.lo>p.hi||p.hi>S)return 2;++s.rows;
    if(i==a)continue;
    const auto a0=variance(p.lo),b0=variance(p.hi);
    const auto vv=variance(std::max(p.lo,std::min(S/2,p.hi)));
    const int64_t vl=std::min(a0,b0)/S,vh=(vv+S-1)/S;
    const int64_t y=int64_t(group(raw[i]))*S;
    if(i>=a+2)++s.targets;
    uint64_t id=start[v];
    for(uint32_t k=v;;k=parent[k],++id){
      auto& l=L[k];
      if(i>=a+2){
       uint8_t h=group(raw[i-1]);uint64_t prior=l.a!=UINT64_MAX&&l.a<i-1?l.a:l.b;
       uint8_t j=2;
       if(prior==UINT64_MAX)++s.missing;
       else {if(prior>=i-1)return 3;j=group(raw[prior]);++s.pairs;}
       auto& C=out[id*6+3*h+j];++C.n;C.dl+=y-p.hi;C.dh+=y-p.lo;C.vl+=vl;C.vh+=vh;
      }
      l.b=l.a;l.a=i;
      if(!k)break;
    }
   }
 }
 if(u!=K)return 4;*stat=s;return 0;
} catch (...) {return 5;}
