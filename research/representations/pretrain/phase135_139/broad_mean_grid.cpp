// Exact directed fixed-grid binary broad neutral means from actual q R32.
// Uses no floating point and no target probability, one pass over old set masses.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
using u128=unsigned __int128;
struct Row {uint64_t lm; int64_t le; uint64_t hm; int64_t he;};
struct Mean{int64_t lo,hi;};
struct Stats{uint64_t rows,forced,positive,negative,lower_zero,wide;};
static_assert(sizeof(Row)==32&&sizeof(Mean)==16);
static bool fraction(uint64_t m,int64_t e, int &half, bool &one) {
  one=false;
  if(!m){half=-1;return true;}
  if(e>=0){if(m!=1||e!=0)return false;half=1;one=true;return true;}
  // k=-e may exceed any machine integer width, compare safely.
  if(e < -127){half=-1;return true;}
  unsigned k=unsigned(-e);
  u128 d=u128(1)<<k; if(u128(m)>d)return false;
  one=u128(m)==d;
  u128 a=u128(m)*2;
  half=a<d?-1:a>d?1:0;return true;
}
static bool mag(uint64_t m,int64_t e,bool in,bool ceiling,unsigned bits,uint64_t &v){
  int h;bool one;
  if(!fraction(m,e,h,one))return false;
  uint64_t S=uint64_t(1)<<bits;
  if((in&&h<=0)||(!in&&h>=0)){v=S;return true;}
  if(in&&one){v=0;return true;}
  if(!in&&!m){v=0;return true;}
  u128 n,d;
  if(in){
    // q>1/2, q<1: denominator shift at most 64.
    if(e>=0||e < -64)return false;
    u128 k=u128(1)<<unsigned(-e);n=(k-m)*S;d=m;
  }else{
    // q<1/2. Huge denominator dominates m*S (bits <= 62).
    if(e < -127){v=ceiling?1:0;return true;}
    if(e>=0)return false;
    u128 k=u128(1)<<unsigned(-e);n=u128(m)*S;d=k-m;
  }
  if(!d)return false;
  u128 z=n/d;if(ceiling&&n%d)++z;
  if(z>S)return false;v=uint64_t(z);return true;
}
extern "C" int broad_mean_grid(const uint8_t*raw,const Row*q,uint64_t N,const uint8_t*mask,
                               unsigned bits,Mean*out,Stats*stats){
  if(!raw||!q||!mask||!out||!stats||bits<2||bits>62)return 1;
  Stats s{};uint64_t S=uint64_t(1)<<bits;
  for(uint64_t i=0;i<N;i++){
    bool in=(mask[raw[i]>>3]>>(raw[i]&7))&1;
    uint64_t a,b;
    bool ok=in ? (mag(q[i].hm,q[i].he,true,false,bits,a)&&mag(q[i].lm,q[i].le,true,true,bits,b))
              : (mag(q[i].lm,q[i].le,false,false,bits,a)&&mag(q[i].hm,q[i].he,false,true,bits,b));
    if(!ok||a>b)return 2;
    out[i]=in?Mean{int64_t(a),int64_t(b)}:Mean{-int64_t(b),-int64_t(a)};
    ++s.rows;s.positive+=in;s.negative+=!in;s.forced+=a==S&&b==S;
    s.lower_zero+=!a;s.wide+=b-a>1;
  }
  *stats=s;return 0;
}
struct Wide{uint64_t lo;int64_t hi;};
struct Counts{uint64_t calls,docs,roles;Wide celllo[4],cellhi[4],mlo,mhi,pairlo,pairhi;};
using i128=__int128;
static Wide pack(i128 v){u128 x=(u128)v;return Wide{uint64_t(x),int64_t(x>>64)};}
extern "C" int broad_grid_counts(const Mean*x,uint64_t N,const uint64_t*O,uint64_t docs,
                                unsigned bits,uint64_t skip,Counts*out){
 if(!x||!O||!out||O[0]||O[docs]!=N||bits<2||bits>62)return 1;
 unsigned bn=0;for(uint64_t z=N;z;z>>=1)++bn;
 if(2*(bits+1)+bn>=127)return 1;
 int64_t S=int64_t(1)<<bits;Counts c{};c.docs=docs;
 i128 L[4]{},H[4]{},M0=0,M1=0,P0=0,P1=0;
 for(uint64_t d=0;d<docs;d++){
  uint64_t a=O[d],b=O[d+1];if(a>b||b>N)return 1;
  if(b-a<=skip)continue;
  a+=skip;c.roles+=b-a;
  for(uint64_t i=a;i<b;i++){
   auto v=x[i];if(v.lo<-S||v.hi>S||v.lo>v.hi)return 2;
   M0+=v.lo;M1+=v.hi;
   if(i==a)continue;
   auto p=x[i-1];
   i128 q[4]={i128(p.lo)*v.lo,i128(p.lo)*v.hi,i128(p.hi)*v.lo,i128(p.hi)*v.hi};
   i128 mn=q[0],mx=q[0];for(auto y:q){if(y<mn)mn=y;if(y>mx)mx=y;}P0+=mn;P1+=mx;
   i128 pl[2]={i128(S)+p.lo,i128(S)-p.hi},ph[2]={i128(S)+p.hi,i128(S)-p.lo};
   i128 vl[2]={i128(S)+v.lo,i128(S)-v.hi},vh[2]={i128(S)+v.hi,i128(S)-v.lo};
   for(unsigned j=0;j<2;j++)for(unsigned k=0;k<2;k++){
      L[2*j+k]+=i128(pl[j])*vl[k];H[2*j+k]+=i128(ph[j])*vh[k];
   }
   ++c.calls;
  }
 }
 for(unsigned i=0;i<4;i++){c.celllo[i]=pack(L[i]);c.cellhi[i]=pack(H[i]);}
 c.mlo=pack(M0);c.mhi=pack(M1);c.pairlo=pack(P0);c.pairhi=pack(P1);*out=c;return 0;
}
struct LeafCount{uint64_t calls;Wide celllo[4],cellhi[4];};
extern "C" int broad_leaf_counts(const Mean*x,const uint32_t*leaf,uint64_t N,const uint64_t*O,
 unsigned long long docs,unsigned bits,uint64_t skip,uint64_t leafn,LeafCount*out){
 if(!x||!leaf||!O||!out||O[0]||O[docs]!=N||bits<2||bits>62||!leafn)return 1;
 unsigned bn=0;for(uint64_t z=N;z;z>>=1)++bn;
 if(2*(bits+1)+bn>=127)return 1;
 auto unpack=[](Wide z)->i128{return i128((u128(uint64_t(z.hi))<<64)|z.lo);};
 int64_t S=int64_t(1)<<bits;
 for(uint64_t j=0;j<leafn;j++)out[j]=LeafCount{};
 for(uint64_t d=0;d<docs;d++){
  uint64_t a=O[d],b=O[d+1];if(a>b||b>N)return 1;if(b-a<=skip+1)continue;
  for(uint64_t i=a+skip+1;i<b;i++){
    uint32_t j=leaf[i];if(j>=leafn)return 2;
    auto v=x[i],p=x[i-1];if(v.lo<-S||v.hi>S||v.lo>v.hi||p.lo<-S||p.hi>S||p.lo>p.hi)return 2;
    i128 pl[2]={i128(S)+p.lo,i128(S)-p.hi},ph[2]={i128(S)+p.hi,i128(S)-p.lo};
    i128 vl[2]={i128(S)+v.lo,i128(S)-v.hi},vh[2]={i128(S)+v.hi,i128(S)-v.lo};
    auto &r=out[j];++r.calls;
    for(unsigned a0=0;a0<2;a0++)for(unsigned b0=0;b0<2;b0++){
      auto k=2*a0+b0;r.celllo[k]=pack(unpack(r.celllo[k])+pl[a0]*vl[b0]);r.cellhi[k]=pack(unpack(r.cellhi[k])+ph[a0]*vh[b0]);
    }
  }
 }
 return 0;
}
