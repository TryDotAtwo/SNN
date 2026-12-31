#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
using PU=uint64_t;
struct PdaPlan {int K,M,S,root,width; const uint16_t*go16;const uint32_t*go32;const uint32_t*out;const uint8_t*tickets;const uint8_t*graph;const int16_t*exp;};
struct PdaState {uint32_t q,s;PU rng;};
static_assert(sizeof(PdaState)==16);
struct PdaFactor{uint32_t q,s;PU n,c,b,a,k;};
static_assert(sizeof(PdaFactor)==48);
HD inline PU rng_next(PU&x){x+=0x9e3779b97f4a7c15ULL;PU z=x;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
HD inline PU rng_below(PU&x,PU n){PU low=(PU(0)-n)%n;for(;;){PU z=rng_next(x);if(z>=low)return z%n;}}
HD inline uint32_t pda_go(PdaPlan p,uint32_t q,uint8_t y){size_t i=(size_t)(q==p.K?p.root:q)*256+y;return p.width==2?p.go16[i]:p.go32[i];}
HD inline uint32_t pda_class(PdaPlan p,uint32_t q){return q==p.K?p.M:p.out[q];}
HD inline PU pda_base_num(PdaPlan p,uint32_t q,int y){auto v=p.tickets+size_t(pda_class(p,q))*255;int z=1;PU n=1;for(int j=7;j>=0;j--){int bit=(y>>j)&1;int a=v[z-1];n*=bit?a:256-a;z=2*z+bit;}return n;}
HD inline int pda_base_draw(PdaPlan p,uint32_t q,PU&r){auto v=p.tickets+size_t(pda_class(p,q))*255;int h=1,y=0;for(int j=0;j<8;j++){int b=rng_below(r,256)<v[h-1];y=(y<<1)|b;h=2*h+b;}return y;}
HD inline bool pda_scale(PdaPlan p,uint32_t q,PU n,PU&a,PU&k){int e=p.exp[q],u=e>0?e:0,v=e<0?-e:0;if(u>=64||v>=64)return false;a=PU(1)<<u;k=PU(1)<<v;return n<=((~PU(0)-a)>>v);}
template<class C> HD inline size_t pda_row(PdaPlan p,PdaState s){return size_t(s.q)*p.S+s.s;}
template<class C> HD inline bool pda_observe(PdaPlan p,PdaState&s,C*N,C*counts,int y){
 size_t i=pda_row<C>(p,s),j=i*256+y;C maximum=C(~C(0));if(N[i]==maximum||counts[j]==maximum)return false;N[i]++;counts[j]++;s.q=pda_go(p,s.q,y);s.s=p.graph[size_t(s.s)*256+y];return true;
}
template<class C> HD inline bool pda_factor(PdaPlan p,PdaState s,const C*N,const C*counts,int y,PdaFactor&v){size_t i=pda_row<C>(p,s);PU a,k,n=N[i];if(!pda_scale(p,s.q,n,a,k))return false;v={s.q,s.s,n,counts[i*256+y],pda_base_num(p,s.q,y),a,k};return true;}
template<class C> HD inline int pda_scalar_draw(PdaPlan p,PdaState&s,const C*N,const C*counts){size_t i=pda_row<C>(p,s);PU a,k,n=N[i];if(!pda_scale(p,s.q,n,a,k))return -1;if(rng_below(s.rng,a+k*n)<a)return pda_base_draw(p,s.q,s.rng);PU z=rng_below(s.rng,n);for(int y=0;y<256;y++){PU c=counts[i*256+y];if(z<c)return y;z-=c;}return -1;}
