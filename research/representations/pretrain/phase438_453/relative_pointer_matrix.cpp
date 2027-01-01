// Exact directed positive simplex tangent for complete RPT1 matrix.
// Owner packed row-major int64 Dlo/Dhi; absolute expert R_k=(S+D_k)/S.
// Sparse actual integer ticket point, common target ratio per row.
// Outputs gradient sums on actual G grid, all columns incl weak/negative
// neutral derivatives. Euler average gradient=N; no numeric optimizer.
#include <cstdint>
#include <cstddef>
#include <limits>
#include <chrono>
#include <cmath>
using U=uint64_t;using I=int64_t;using W=__uint128_t;using Z=__int128_t;
static constexpr W WM=~W(0);
static bool mul(W a,W b,W&z){if(a&&b>WM/a)return false;z=a*b;return true;}
static bool add(W a,W b,W&z){if(b>WM-a)return false;z=a+b;return true;}
static bool nonnegative(U S,I d,W&v){Z x=Z(S)+Z(d);if(x<0)return false;v=W(x);return true;}
extern "C" int rpt_simplex_gradient(const I*lo,const I*hi,U N,U K,U S,const U*cols,const U*tickets,U M,U G,double seconds,U*outlo,U*outhi){
 // rc 0 complete, 1 deadline, 2 width/positive-lower refusal,
 // rc 3 invalid ABI/row. Owner checks actual source buffer extents.
 if(!lo||!hi||!cols||!tickets||!outlo||!outhi||!N||!K||!M||!S||!G||M>K||K>SIZE_MAX/N/sizeof(I)||!(seconds>0)||!std::isfinite(seconds))return 3;
 U T=0;
 for(U j=0;j<M;j++){if(cols[j]>=K||!tickets[j]||(j&&cols[j-1]>=cols[j])||tickets[j]>std::numeric_limits<U>::max()-T)return 3;T+=tickets[j];}
 W TG;if(!mul(W(T),W(G),TG))return 2;
 for(U j=0;j<K;j++)outlo[j]=outhi[j]=0;
 auto start=std::chrono::steady_clock::now();
 for(U i=0;i<N;i++){
  if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)return 1;
  U q=i*K;W rlo=0,rhi=0;
  for(U j=0;j<M;j++){
   U k=q+cols[j];W a,b,x,y;
   if(lo[k]>hi[k]||!nonnegative(S,lo[k],a)||!nonnegative(S,hi[k],b))return 3;
   if(!mul(a,W(tickets[j]),x)||!mul(b,W(tickets[j]),y)||!add(rlo,x,rlo)||!add(rhi,y,rhi))return 2;
  }
  if(!rlo||rhi<rlo)return 2; // exact owner reserve/interior fallback
  for(U j=0;j<K;j++){
   U k=q+j;W a,b,x,y;
   if(lo[k]>hi[k]||!nonnegative(S,lo[k],a)||!nonnegative(S,hi[k],b))return 3;
   if(!mul(a,TG,x)||!mul(b,TG,y))return 2;
   W l=x/rhi,h=y/rlo;if(y%rlo){if(h==WM)return 2;h++;}
   if(l>W(std::numeric_limits<U>::max()-outlo[j])||h>W(std::numeric_limits<U>::max()-outhi[j]))return 2;
   outlo[j]+=U(l);outhi[j]+=U(h);
  }
 }
 return 0;
}

