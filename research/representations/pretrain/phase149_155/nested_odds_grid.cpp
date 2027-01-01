// Exact directed portable nested same-mask group odds -> public mass and
// neutral observation expectation grids. One original immutable R32 input
// pass. Actual compiled products; no observer, no source fitting.
#include "public_odds_native.cpp"
namespace nested_grid {
using namespace ncl_online;
using public_odds_native::Rate;using public_odds_native::predict;using public_odds_native::point;using public_odds_native::validateRate;
using public_odds_native::ClockGuard;using u128=unsigned __int128;
struct Grid{int64_t lo,hi;};
struct Stats{uint64_t rows=0,docs=0,bop_active=0,rop_active=0,product_active=0,forced=0,mean_wide=0,q_wide=0;double seconds=0;};
static bool grid(S x,unsigned bits,bool ceil,int64_t& z){
 uint64_t m=x.m;int64_t e=x.e;if(!m){z=0;return true;}const uint64_t SC=uint64_t(1)<<bits;
 if(e>=0){if(m!=1||e!=0)return false;z=SC;return true;}
 if(e>=-63&&m>(uint64_t(1)<<unsigned(-e)))return false;
 int64_t k=e+int64_t(bits);uint64_t v;
 if(k>=0){if(k>=64||m>SC>>k)return false;v=m<<k;}
 else if(k<=-64)v=ceil?1:0;
 else{unsigned j=unsigned(-k);v=(m>>j)+(ceil&&(m&((uint64_t(1)<<j)-1))!=0);}
 if(v>SC)return false;z=v;return true;
}
static bool fraction(S x,int& half,bool& one){
 uint64_t m=x.m;int64_t e=x.e;one=false;
 if(!m){half=-1;return true;}
 if(e>=0){if(m!=1||e!=0)return false;half=1;one=true;return true;}
 if(e < -127){half=-1;return true;}
 unsigned k=unsigned(-e);u128 d=u128(1)<<k;if(u128(m)>d)return false;
 one=u128(m)==d;u128 a=u128(m)*2;half=a<d?-1:a>d?1:0;return true;
}
static bool mag(S x,bool in,bool ceiling,unsigned bits,int64_t& v){
 int h;bool one;if(!fraction(x,h,one))return false;uint64_t SC=uint64_t(1)<<bits;
 if((in&&h<=0)||(!in&&h>=0)){v=SC;return true;}
 if(in&&one){v=0;return true;}if(!in&&!x.m){v=0;return true;}
 u128 n,d;uint64_t m=x.m;int64_t e=x.e;
 if(in){if(e>=0||e < -64)return false;u128 k=u128(1)<<unsigned(-e);n=(k-m)*SC;d=m;}
 else{if(e < -127){v=ceiling?1:0;return true;}if(e>=0)return false;u128 k=u128(1)<<unsigned(-e);n=u128(m)*SC;d=k-m;}
 if(!d)return false;u128 z=n/d;if(ceiling&&n%d)++z;if(z>SC)return false;v=int64_t(z);return true;
}
static uint64_t id(const void* p,unsigned w,uint64_t i){return w==1?static_cast<const uint8_t*>(p)[i]:w==2?static_cast<const uint16_t*>(p)[i]:static_cast<const uint32_t*>(p)[i];}
}
extern "C" int nested_odds_grid(const uint8_t* raw,const uint32_t* leaf,const R* q,uint64_t N,
 const uint64_t* O,uint64_t docs,const uint8_t* mask,const uint32_t* oldmap,uint64_t leaves,uint64_t warm,uint64_t nb,
 const void* newids,unsigned width,uint64_t nr,const uint32_t* products,const public_odds_native::Rate* rates,uint64_t np,
 unsigned bits,nested_grid::Grid* qout,nested_grid::Grid* mout,double sec,nested_grid::Stats* stat) try{
 using namespace nested_grid;using namespace ncl_online;
 if(!stat||!raw||!leaf||!q||!O||!mask||!oldmap||!newids||!products||!rates||!leaves||!nb||!nr||!np||!mout||!warm||
   O[0]||O[docs]!=N||bits<2||bits>62||(width!=1&&width!=2&&width!=4)||nb>SIZE_MAX/nr||leaves>SIZE_MAX/2)return 1;
 ClockGuard T(sec);nested_grid::Stats a{};const int64_t SC=int64_t(1)<<bits;
 for(uint64_t i=0;i<np;i++)validateRate(rates[i]);
 if(rates[0].sign)return 1;
 auto group=[&](uint8_t y){return bool((mask[y>>3]>>(y&7))&1);};
 for(uint64_t d=0;d<docs;d++){
  uint64_t l=O[d],h=O[d+1];if(l>h||h>N)return 1;++a.docs;
  for(uint64_t i=l;i<h;i++){
   if((i&65535)==0)T.check();uint32_t k=leaf[i];if(k>=leaves)return 2;
   uint64_t b=i-l<warm?0:oldmap[2*k+group(raw[i-1])],r=id(newids,width,i);
   if(b>=nb||r>=nr)return 2;uint64_t x=products[b*nr+r];if(x>=np)return 2;
   a.bop_active+=b!=0;a.rop_active+=r!=0;a.product_active+=x!=0;
   R z=frozen_context::proper(q[i]);if(x){R L=predict(rates[x],point(z.lo)),H=predict(rates[x],point(z.hi));z={L.lo,H.hi};}
   Grid Q,M;int64_t m,n;
   if(!grid(z.lo,bits,false,Q.lo)||!grid(z.hi,bits,true,Q.hi)||Q.lo>Q.hi)return 3;
   bool in=group(raw[i]);
   if(in){if(!mag(z.hi,true,false,bits,m)||!mag(z.lo,true,true,bits,n))return 3;M={m,n};}
   else{if(!mag(z.lo,false,false,bits,m)||!mag(z.hi,false,true,bits,n))return 3;M={-n,-m};}
   if(M.lo>M.hi||M.lo<-SC||M.hi>SC)return 3;
   if(qout)qout[i]=Q;mout[i]=M;++a.rows;a.forced+=M.lo==M.hi&&(M.lo==SC||M.lo==-SC);a.mean_wide+=M.hi-M.lo>1;a.q_wide+=Q.hi-Q.lo>1;
  }
 }
 T.check();a.seconds=T.elapsed_now();*stat=a;return 0;
}catch(...){return 4;}
