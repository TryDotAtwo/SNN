// Proper positive conditional edit transducer, exact outward long-double
// score bounds; nearest-mode forward/backward counts are proposals only.
#include <cstdint>
#include <vector>
#include <array>
#include <cmath>
#include <cfenv>
#include <limits>
#include <algorithm>
#include <cstring>
#pragma STDC FENV_ACCESS ON
using L=long double;using U8=uint8_t;using U32=uint32_t;using U64=uint64_t;using I64=int64_t;
enum{DROP,COPY,INS,REP,STOP,JUMP,ACTIONS};
struct Round{int old;Round(int dir):old(std::fegetround()){std::fesetround(dir);}~Round(){std::fesetround(old);}};
struct R{std::array<L,ACTIONS>p{};};
static L base(U64 n){return std::ldexp(L(n),-64);}
static bool finite(L x){return std::isfinite(x)&&x>=0;}
static L logprob(U64 m,I64 e){return std::log(L(m))+L(e)*std::log(2.L);}
static bool normalize_rows(const U8*T,int nr,std::vector<R>&R0){
 R0.resize(nr);for(int r=0;r<nr;r++){unsigned n=0;for(int a=0;a<ACTIONS;a++){U8 x=T[r*ACTIONS+a];if(x>16)return false;n+=x;}if(!n)return false;for(int a=0;a<ACTIONS;a++)R0[r].p[a]=L(T[r*ACTIONS+a])/L(n);}
 return true;
}
extern "C" int roundcheck(){
 if(std::numeric_limits<L>::radix!=2||std::numeric_limits<L>::digits!=64||!std::numeric_limits<L>::is_iec559)return 1;
 volatile L a=1,b=3,lo,hi;
 {Round r(FE_DOWNWARD);lo=a/b;}{Round r(FE_UPWARD);hi=a/b;}
 return !(lo<hi);
}
extern "C" int edit_eval(const U8*raw,const U32*length,const U32*slen,int docs,const U64*BN,
 const U8*T,const uint16_t*map,int nr,int endrow,int gate,int mode,
 U64*mant,I64*expo,double*expected,double*weights){
 if(roundcheck()||docs<=0||nr<=0||endrow<0||endrow>=nr||gate<0||gate>256||mode<-1||mode>1)return 1;
 Round rd(mode<0?FE_DOWNWARD:mode>0?FE_UPWARD:FE_TONEAREST);
 std::vector<R> rows;if(!normalize_rows(T,nr,rows))return 2;
 for(int b=0;b<256;b++)if(map[b]>=nr)return 3;
 bool fb=mode==0;if(fb&&(!expected||!weights))return 4;
 if(fb)std::fill(expected,expected+257*ACTIONS,0.);
 size_t off=0;
 for(int doc=0;doc<docs;doc++){
  size_t m=slen[doc],len=length[doc];if(len<m+2||raw[off+m]!=255||raw[off+len-1]!=254)return 5;
  size_t n=len-m-1; // output including final FE.
  const U8*x=raw+off;const U8*y=x+m+1;const U64*bn=BN+off+m+1;size_t S=m+1;
  std::array<U32,256>cnt{};std::vector<R>P(S);
  for(size_t i=0;i<m;i++){if(x[i]>=254)return 6;cnt[x[i]]++;P[i]=rows[map[x[i]]];}
  P[m]=rows[endrow];if(P[m].p[DROP]||P[m].p[COPY]||P[m].p[REP]||P[m].p[JUMP]||!P[m].p[INS]||!P[m].p[STOP])return 7;
  std::vector<L>p(S),u(S),v(S);p[0]=1;std::vector<L>U;
  if(fb){if(n>std::numeric_limits<size_t>::max()/S)return 8;U.resize(n*S);}
  I64 shift=0;L logb=0;
  for(size_t t=0;t<n;t++){
   U8 c=y[t];bool terminal=t+1==n;if((c==254)!=terminal||!bn[t])return 9;
   L B=base(bn[t]);if(fb)logb+=std::log(B);
   u[0]=p[0];for(size_t i=1;i<S;i++)u[i]=p[i]+u[i-1]*P[i-1].p[DROP];
   if(fb)std::copy(u.begin(),u.end(),U.data()+t*S);
   L s=0;int e=0;
   if(terminal){
    for(size_t i=0;i<S;i++){auto&r=P[i].p;s+=u[i]*(r[STOP]+B*(r[INS]+r[REP]));}
   }else{
    std::fill(v.begin(),v.end(),0.L);L j=0;
    for(size_t i=0;i<S;i++){
     auto&r=P[i].p;L a=u[i];v[i]+=a*r[INS]*B;
     if(i<m){v[i+1]+=a*r[REP]*B;if(x[i]==c){v[i+1]+=a*r[COPY];j+=a*r[JUMP];}}
    }
    if(j>0){if(!cnt[c])return 10;L a=j/L(cnt[c]);for(size_t i=0;i<m;i++)if(x[i]==c)v[i+1]+=a;}
    for(L z:v)s+=z;
   }
   if(!std::isfinite(s)||s<0)return 11;
   if(s==0){ // downward all-zero lower certificate is valid, not a training proposal.
    if(mode<0){mant[doc]=0;expo[doc]=0;break;}return 12;
   }
   L q=std::frexp(s,&e);if(!(q>=0.5L&&q<1.L))return 13;
   shift+=e;
   if(terminal){mant[doc]=U64(std::ldexp(q,64));expo[doc]=shift-64;break;}
   for(size_t i=0;i<S;i++){p[i]=std::ldexp(v[i],-e);if(!finite(p[i]))return 14;}
  }
  if(fb){
   if(!mant[doc])return 15;
   L le=logprob(mant[doc],expo[doc]);L rho=0;
   if(gate==256)rho=1;else if(gate){L r=std::log(L(256-gate)/L(gate))+logb-le;if(r>0){L h=std::exp(-r);rho=h/(1+h);}else rho=1/(1+std::exp(r));}
   std::fill(weights+off,weights+off+m+1,1.);
   std::vector<L>next(S),beta(S),core(S); // beta suffix scaling independent
   for(size_t t=n;t--;){
    U8 c=y[t];bool terminal=t+1==n;L B=base(bn[t]);L mean=0;
    if(!terminal&&cnt[c]){for(size_t i=0;i<m;i++)if(x[i]==c)mean+=next[i+1];mean/=L(cnt[c]);}
    for(size_t i=0;i<S;i++){
     auto&r=P[i].p;
     if(terminal)core[i]=r[STOP]+B*(r[INS]+r[REP]);
     else{
      L z=r[INS]*B*next[i];if(i<m){z+=r[REP]*B*next[i+1];if(x[i]==c)z+=r[COPY]*next[i+1]+r[JUMP]*mean;}core[i]=z;
     }
    }
    beta[m]=core[m];for(size_t i=m;i--;)beta[i]=core[i]+P[i].p[DROP]*beta[i+1];
    const L*a=U.data()+t*S;L den=0;for(size_t i=0;i<S;i++)den+=a[i]*core[i];
    if(!(den>0&&std::isfinite(den)))return 16;
    L bg=0,esum=0;
    for(size_t i=0;i<S;i++){
     auto&r=P[i].p;L v[6]{};L z=a[i];
     if(i<m)v[DROP]=z*r[DROP]*beta[i+1];
     if(terminal){v[STOP]=z*r[STOP];v[INS]=z*r[INS]*B;v[REP]=z*r[REP]*B;}
     else{
      v[INS]=z*r[INS]*B*next[i];
      if(i<m){v[REP]=z*r[REP]*B*next[i+1];if(x[i]==c){v[COPY]=z*r[COPY]*next[i+1];v[JUMP]=z*r[JUMP]*mean;}}
     }
     int k=i<m?x[i]:256;
     for(int j=0;j<ACTIONS;j++){v[j]/=den;if(!finite(v[j]))return 17;expected[k*ACTIONS+j]+=double(rho*v[j]);if(j!=DROP)esum+=v[j];}
     bg+=v[INS]+v[REP];
    }
    L ne=64.L*L(S+1)*std::numeric_limits<L>::epsilon();L tol=ne<.5L?ne/(1-ne):1.L;if(!std::isfinite(bg)||!std::isfinite(esum)||std::abs(esum-1)>tol||bg>1+tol)return 18;
    weights[off+m+1+t]=double((1-rho)+rho*std::min(1.L,bg));
    L mx=0;for(L z:beta)mx=std::max(mx,z);if(!(mx>0&&std::isfinite(mx)))return 19;
    int e;std::frexp(mx,&e);for(size_t i=0;i<S;i++)next[i]=std::ldexp(beta[i],-e);
   }
  }
  off+=len;
 }
 return 0;
}

