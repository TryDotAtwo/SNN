#pragma once
#include "apq_device_interval.h"
#ifdef __CUDACC__
#define APQD __host__ __device__
#else
#define APQD
#endif
// One CTA owns one complete independent raw stream. No allocations in step.
// Signed experts, immutable bit tickets, finite packed PPM arenas and raw tape
// all belong to the same portable checkpoint/causal contract.
struct APQRec{uint32_t a,b,c;};static_assert(sizeof(APQRec)==12);
struct APQExpertD{int a,g,b,ppm;uint16_t prior;};
struct APQModelD{
 uint32_t K,M,root,J,P;
 const uint16_t* go16;const uint32_t*go32;
 const uint32_t*cls;const uint8_t*bits;const APQExpertD*eg;
 APQD uint64_t num(uint32_t q,uint8_t y)const{
  auto v=bits+uint64_t(q==K?M:cls[q])*255;int h=1;uint64_t p=1;
  for(int j=7;j>=0;j--){int bit=(y>>j)&1,z=v[h-1];p*=bit?z:256-z;h=2*h+bit;}
  return p;
 }
 APQD uint32_t go(uint32_t q,uint8_t y)const{uint64_t j=uint64_t(q==K?root:q)*256+y;return go16?go16[j]:go32[j];}
};
struct APQPpmD{
 APQRec*r;uint32_t used,cap;int order;uint64_t dropped;
 APQD uint32_t alloc(APQRec v){if(used>=cap)return 0;r[used]=v;return used++;}
 APQD uint32_t child(uint32_t p,uint8_t y,bool make){
  for(uint32_t k=r[p].a;k;k=r[k].a)if(r[k].c==y)return r[k].b;
  if(!make||cap-used<2)return 0;uint32_t c=alloc({0,0,0}),k=alloc({r[p].a,c,y});r[p].a=k;return c;
 }
 APQD void update(uint32_t p,uint8_t y){
  for(uint32_t k=r[p].b;k;k=r[k].a)if(r[k].c==y){r[k].b++;r[p].c++;return;}
  uint32_t k=alloc({r[p].b,1,y});if(k){r[p].b=k;r[p].c++;}else dropped++;
 }
 APQD void observe(const uint8_t*tape,uint64_t t,uint8_t y){
  uint32_t p=1;update(p,y);for(int j=1;j<=order&&uint64_t(j)<=t;j++){
   auto k=child(p,tape[t-j],true);if(!k){dropped++;break;}p=k;update(p,y);
  }
 }
};
template<class F> struct APQCoefD{APQI<F>A,L,G;};
template<class F,class Count> struct APQSeqD{
 uint32_t q;uint64_t len,cap,goal;
 Count *n,*c,*global;
 uint8_t*tickets,*tape;
 APQPpmD*ppm;
 // Scratch fully sized at admission from J,P,max PPM order.
 APQCoefD<F>*coef;APQI<F>*ppm_law,*scores,*masses;
 uint32_t*path;uint32_t path_cap;bool*seen;int*projected;
 APQI<F>A,L,G;
 // 0 ready, 1 rank unresolved, 2 ticket unresolved, 3 resource, 4 done.
 int status,held_y;uint64_t fast_rank,fast_commit,rank_fail,commit_fail;
 APQD uint8_t*tk(APQModelD m){return tickets+uint64_t(q)*m.J;}
 APQD bool resource(APQModelD m){
  return q<=m.K&&len<cap&&len<uint64_t(Count(-1))&&(!m.P||len<uint64_t(UINT32_MAX)-256);
 }
 APQD bool ppm_prepare(APQPpmD &p,APQI<F>*out){
  using I=APQI<F>;if(p.order<0||uint64_t(p.order)+1>path_cap||p.cap<2||p.used>p.cap)return false;
  uint32_t np=1;path[0]=1;
  for(int j=1;j<=p.order&&uint64_t(j)<=len;j++){auto k=p.child(path[np-1],tape[len-j],false);if(!k)break;path[np++]=k;}
  for(int y=0;y<256;y++)seen[y]=false;
  int av=256;I pre=I::exact(1);
  for(uint32_t z=np;z&&av;z--){
   uint32_t s=path[z-1];uint64_t N=0,d=0;
   for(uint32_t k=p.r[s].b;k;k=p.r[k].a)if(!seen[p.r[k].c]){N+=p.r[k].b;d++;}
   if(!d)continue;I den=I::integer(N+(d==uint64_t(av)?0:d));
   for(uint32_t k=p.r[s].b;k;k=p.r[k].a)if(!seen[p.r[k].c]){
    int y=p.r[k].c;seen[y]=true;av--;out[y]=pre*I::integer(p.r[k].b)/den;
   }
   if(av)pre=pre*I::integer(d)/den;
  }
  if(av){I v=pre/I::integer(av);for(int y=0;y<256;y++)if(!seen[y])out[y]=v;}
  return true;
 }
 APQD bool prepare(APQModelD m){
  using I=APQI<F>;if(!resource(m)){status=3;return false;}
  A=L=G=I::exact(0);auto*w=tk(m);
  for(uint32_t j=0;j<m.J;j++){auto e=m.eg[j];if(e.g==2){if(e.ppm<0||uint32_t(e.ppm)>=m.P||!ppm_prepare(ppm[e.ppm],ppm_law+uint64_t(e.ppm)*256)){status=3;return false;}continue;}
   I a=I::dyadic(e.a),b=e.g==1?I::dyadic(e.b):I::exact(0),D=a+I::integer(n[q])+b*I::integer(len);
   auto &z=coef[j];z={a/D,I::exact(1)/D,b/D};I wj=I::integer(w[j]);A=A+wj*z.A;L=L+wj*z.L;G=G+wj*z.G;
  }
  if(!A.good()||!L.good()||!G.good()){status=1;rank_fail++;return false;}return true;
 }
 APQD APQI<F> score(APQModelD m,int y){
  using I=APQI<F>;I v=A*(I::integer(m.num(q,y))*I::dyadic(-64))+L*I::integer(c[uint64_t(q)*256+y])+G*I::integer(global[y]);
  auto*w=tk(m);for(uint32_t j=0;j<m.J;j++)if(m.eg[j].g==2)v=v+I::integer(w[j])*ppm_law[uint64_t(m.eg[j].ppm)*256+y];return v;
 }
 APQD int rank(){
  int best=0;for(int y=0;y<256;y++){if(!scores[y].good())return -1;if(scores[y].lo>scores[best].lo)best=y;}
  for(int y=0;y<256;y++)if(y!=best){
   if(scores[best].lo>scores[y].hi)continue;
   if(y>best&&scores[best].lo==scores[y].hi&&scores[best].lo==scores[best].hi&&scores[y].lo==scores[y].hi)continue;
   return -1;
  }return best;
 }
 APQD void advance(APQModelD m,uint8_t y){
  n[q]++;c[uint64_t(q)*256+y]++;global[y]++;tape[len]=y;
  for(uint32_t j=0;j<m.P;j++)ppm[j].observe(tape,len,y);
  len++;q=m.go(q,y);status=len>=goal?4:0;
 }
 APQD bool posterior(APQModelD m,uint8_t y){
  using I=APQI<F>;auto*w=tk(m);I b=I::integer(m.num(q,y))*I::dyadic(-64);
  for(uint32_t j=0;j<m.J;j++){
   auto e=m.eg[j];I p=e.g==2?ppm_law[uint64_t(e.ppm)*256+y]:(coef[j].A*b+coef[j].L*I::integer(c[uint64_t(q)*256+y])+coef[j].G*I::integer(global[y]));
   masses[j]=I::integer(w[j])*p;
  }
  if(!apq_project(masses,m.J,256,projected)){held_y=y;status=2;commit_fail++;return false;}
  for(uint32_t j=0;j<m.J;j++)w[j]=projected[j];fast_commit++;advance(m,y);return true;
 }
 // Host computes fallback from exact current APQ prefix; validates epoch,
 // status, chosen byte (if rank already certified) and positive tickets.
 APQD bool fallback(APQModelD m,uint64_t epoch,uint8_t y,const uint8_t*row){
  if(epoch!=len||(status!=1&&status!=2)||!resource(m)||(status==2&&y!=held_y))return false;
  unsigned sum=0;for(uint32_t j=0;j<m.J;j++){if(!row[j])return false;sum+=row[j];}if(sum!=256)return false;
  auto*w=tk(m);for(uint32_t j=0;j<m.J;j++)w[j]=row[j];advance(m,y);return true;
 }
};
#undef APQD
