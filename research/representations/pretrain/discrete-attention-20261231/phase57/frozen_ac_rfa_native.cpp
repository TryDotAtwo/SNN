#include <stdint.h>
#include <stddef.h>
extern "C" int frozen_ac_rfa(const uint8_t* raw,uint64_t N,const int32_t* ch0,const int32_t* ch1,const int32_t* out,uint32_t states,uint32_t bos,uint32_t ctxs,const uint32_t* tr,uint32_t K,const uint64_t* n,const uint64_t* d,uint64_t* count,uint64_t* witness){
 if(!states||bos>=states||!ctxs||!K)return 1;
 uint32_t a=bos,s=0;uint64_t v=0,w=0;
 for(uint64_t i=0;i<N;++i){const uint8_t x=raw[i];for(unsigned p=0;p<8;++p){
  const int32_t j=out[uint64_t(a)*8+p];if(j<0||uint32_t(j)>=ctxs)return 2;
  const uint64_t k=uint64_t(s)*ctxs+uint32_t(j);const unsigned b=(x>>(7-p))&1;
  const uint64_t nn=n[k],dd=d[k];if(!nn||nn>=dd)return 3;
  v+=b?nn:dd-nn;w+=dd;++count[2*k+b];
  const int32_t aa=b?ch1[a]:ch0[a];if(aa<0||uint32_t(aa)>=states)return 4;a=aa;
 }s=tr[uint64_t(x)*K+s];if(s>=K)return 5;}
 witness[0]=v;witness[1]=w;return 0;
}
