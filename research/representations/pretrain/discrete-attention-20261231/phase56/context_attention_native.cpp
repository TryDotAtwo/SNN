// Source-only C++ reference for scalar signed causal context attention.
// Proposal uses floating arithmetic, acceptance uses directed integer bounds.
#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
using U=unsigned __int128; using S=__int128;
struct Event{uint32_t ctx,n1,d;};static_assert(sizeof(Event)==12);
static int bits(U n){if(!n)return 0;uint64_t hi=uint64_t(n>>64);return hi?128-__builtin_clzll(hi):64-__builtin_clzll(uint64_t(n));}
static int8_t sg(long double x){return (x>0)-(x<0);}
static bool valid(const Event&e,uint32_t C){return e.ctx<C && e.n1>0 && e.n1<e.d;}
extern "C" int propose(const Event* E,const uint8_t* Y,uint64_t N,uint32_t C,int8_t*Q,int8_t*K,double*QM,double*KM){
 if(!N||N>uint64_t(INT64_MAX)/3)return 4; std::vector<long double>g(C,0);uint64_t cnt[2]={0,0};
 for(uint64_t t=0;t<N;t++){auto e=E[t];if(!valid(e,C)||Y[t]>1)return 1;g[e.ctx]+=(long double)Y[t]-(long double)e.n1/e.d;cnt[Y[t]]++;}
 for(uint32_t c=0;c<C;c++)K[c]=sg(g[c]);
 // If empirical residual seed identically zero, data-derived value contrast.
 if(std::none_of(K,K+C,[](int8_t x){return x!=0;})){
  std::fill(g.begin(),g.end(),0);for(uint64_t t=0;t<N;t++)g[E[t].ctx]+=(long double)Y[t]-(long double)cnt[1]/N;
  for(uint32_t c=0;c<C;c++)K[c]=sg(g[c]);
 }
 std::fill(g.begin(),g.end(),0);int64_t W[2]={0,0};uint64_t H[2]={0,0};
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];long double b=(long double)(y?e.n1:e.d-e.n1)/e.d;
  if(t)g[e.ctx]+=((long double)W[y]-(long double)H[y]*(W[0]+W[1])/t)/(2*t*b);
  W[y]+=K[e.ctx];H[y]++;
 }
 for(uint32_t c=0;c<C;c++){Q[c]=sg(g[c]);QM[c]=double(fabsl(g[c]));}
 std::fill(g.begin(),g.end(),0);long double A[2]={0,0},T=0;H[0]=cnt[0];H[1]=cnt[1];
 for(uint64_t t=N;t--;){auto e=E[t];unsigned y=Y[t];H[y]--;g[e.ctx]+=A[y]-T;
  if(t){long double b=(long double)(y?e.n1:e.d-e.n1)/e.d;long double v=(long double)Q[e.ctx]/(2*t*b);A[y]+=v;T+=v*(long double)H[y]/t;}
 }
 for(uint32_t c=0;c<C;c++){K[c]=sg(g[c]);KM[c]=double(fabsl(g[c]));}
 return 0;
}
extern "C" int make_ratios(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,const int8_t*Q,const int8_t*K,uint64_t*A,uint64_t*B,int*outbits){
 if(N>uint64_t(INT64_MAX)/3)return 4; uint64_t cnt[2]={0,0};int64_t w[2]={0,0};int m=0;
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];if(!valid(e,C)||y>1||std::abs(int(Q[e.ctx]))>1||std::abs(int(K[e.ctx]))>1)return 1;
  if(!t)A[t]=B[t]=1;
  else{
   S nom=2*S(cnt[y])+S(Q[e.ctx])*w[y],den=2*S(t)+S(Q[e.ctx])*(S(w[0])+w[1]);
   if(nom<0||den<=0||nom>den)return 2;
   U a=U(nom)*e.d,b=U(den)*(y?e.n1:e.d-e.n1);
   if(a>UINT64_MAX||b>UINT64_MAX||!b)return 3; A[t]=(uint64_t)a;B[t]=(uint64_t)b;m=std::max(m,std::max(bits(a),bits(b)));
  }
  cnt[y]++;w[y]+=K[e.ctx];
 }
 *outbits=std::max(m,1);return 0;
}
// Directed derivative sign for dyadic p/2^b. Scale chosen from actual bit cap.
extern "C" int derivative(const uint64_t*A,const uint64_t*B,uint64_t N,int maxbits,unsigned b,uint64_t p,int*sgn,int*prec,uint64_t*lo_hi,uint64_t*lo_lo,uint64_t*hi_hi,uint64_t*hi_lo){
 if(b>=63||p>=(uint64_t(1)<<b)||!N)return 1;
 U S0=U(1)<<b;int termbits=maxbits;
 if(p){U k=std::min<U>(p,S0-p);termbits=bits((S0+k-1)/k);}
 int r=std::min(126-maxbits-int(b),124-bits(N)-termbits);
 if(r<0){*sgn=2;*prec=0;*lo_hi=*hi_hi=0;*lo_lo=*hi_lo=0;return 4;}
 S lo=0,hi=0;
 for(uint64_t i=0;i<N;i++){U den=(S0-p)*B[i]+U(p)*A[i];if(!den)return 2;bool pos=A[i]>=B[i];U d=pos?A[i]-B[i]:B[i]-A[i];U v=(d*S0)<<r;U q=v/den;bool rem=v%den;
  if(pos){lo+=S(q);hi+=S(q)+rem;} else {lo-=S(q)+rem;hi-=S(q);}
 }
 *sgn=lo>0?1:hi<0?-1:lo==0&&hi==0?0:2;*prec=r;
 *lo_hi=uint64_t(U(lo)>>64);*lo_lo=uint64_t(U(lo));*hi_hi=uint64_t(U(hi)>>64);*hi_lo=uint64_t(U(hi));return 0;
}
struct Table{int h,r,u;uint64_t q,curve;const uint64_t*l,*v;};
static void lg(U n,const Table&T,S&lo,S&hi){
 int k=bits(n)-1;int s=k-T.h;uint64_t m=uint64_t(1)<<T.h,i;
 if(s<=0){i=uint64_t(n<<(-s))-m;lo=S(k)*T.q+T.l[i];hi=S(k)*T.q+T.v[i];return;}
 U j=n>>s,rem=n-(j<<s);i=uint64_t(j)-m;
 uint64_t a=T.l[i],b=T.v[i];if(!rem){lo=S(k)*T.q+a;hi=S(k)*T.q+b;return;}
 U x,y;if(s<=T.u)x=y=rem<<(T.u-s);else{int z=s-T.u;x=rem>>z;y=x+((x<<z)!=rem);}
 uint64_t c=T.l[i+1],d=T.v[i+1];U scale=U(1)<<T.u;
 U L=a+((U(c-a)*x)>>T.u);U z=U(d-b)*y;U H=b+(z>>T.u)+((z&(scale-1))!=0)+T.curve;
 lo=S(k)*T.q+S(L);hi=S(k)*T.q+S(std::min<U>(H,T.q));
}
extern "C" int score(const uint64_t*A,const uint64_t*B,uint64_t N,unsigned b,uint64_t p,
 int h,int r,int u,const uint64_t*l,const uint64_t*v,uint64_t curve,uint64_t codebits,int64_t*outlo,int64_t*outhi){
 if(b>=63||p>=(uint64_t(1)<<b)||h<0||h>30||r<0||r>61||u<0||u>63)return 1;
 if(!p){*outlo=*outhi=0;return 0;}
 if((U(codebits)+U(N)*256)*(U(1)<<r)>=(U(1)<<126))return 4;
 U S0=U(1)<<b;Table T{h,r,u,uint64_t(1)<<r,curve,l,v};
 S lo=-S(codebits)*T.q,hi=lo;
 for(uint64_t i=0;i<N;i++){
  U n=(S0-p)*B[i]+U(p)*A[i];if(!n||!B[i])return 2;
  S a,c,d,e;lg(n,T,a,c);lg(B[i],T,d,e);
  lo+=a-e-S(b)*T.q;hi+=c-d-S(b)*T.q;
 }
 if(lo<INT64_MIN||hi>INT64_MAX||lo>hi)return 3;
 *outlo=(int64_t)lo;*outhi=(int64_t)hi;return 0;
}
extern "C" int refine_fixed(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,int8_t*Q,int8_t*K,int*changes){
 if(!N||N>uint64_t(INT64_MAX)/3)return 4;
 std::vector<long double>g(C,0);int64_t W[2]={0,0};uint64_t H[2]={0,0};
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];if(!valid(e,C)||y>1)return 1;long double b=(long double)(y?e.n1:e.d-e.n1)/e.d;
  if(t)g[e.ctx]+=((long double)W[y]-(long double)H[y]*(W[0]+W[1])/t)/(2*t*b);
  W[y]+=K[e.ctx];H[y]++;
 }
 int n=0;for(uint32_t c=0;c<C;c++)if(Q[c]&&g[c]&&Q[c]!=sg(g[c])){Q[c]=sg(g[c]);n++;}
 std::fill(g.begin(),g.end(),0);long double A[2]={0,0},T=0;
 for(uint64_t t=N;t--;){auto e=E[t];unsigned y=Y[t];H[y]--;g[e.ctx]+=A[y]-T;
  if(t){long double b=(long double)(y?e.n1:e.d-e.n1)/e.d;long double v=(long double)Q[e.ctx]/(2*t*b);A[y]+=v;T+=v*(long double)H[y]/t;}
 }
 for(uint32_t c=0;c<C;c++)if(K[c]&&g[c]&&K[c]!=sg(g[c])){K[c]=sg(g[c]);n++;}
 *changes=n;return 0;
}
extern "C" int optimistic_ratios(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,uint64_t*A,uint64_t*B,int*outbits){
 uint64_t H[2]={0,0};int m=1;
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];if(!valid(e,C)||y>1)return 1;
  if(!t)A[t]=B[t]=1;else{
   U a=3*U(H[y])*e.d,b=(U(t)+2*U(H[y]))*(y?e.n1:e.d-e.n1);
   if(a>UINT64_MAX||b>UINT64_MAX||!b)return 2;
   A[t]=(uint64_t)a;B[t]=(uint64_t)b;m=std::max(m,std::max(bits(a),bits(b)));
  }H[y]++;
 }
 *outbits=m;return 0;
}
// Residualized attention: memory values are nearest dyadic base residuals,
// not raw bits. A/B is EXACT ratio at lambda=1 of the declared quantized law.
static int residual_value(const Event&e,unsigned y,unsigned p,int64_t&v){
 S n=(y?S(e.d)-e.n1:-S(e.n1));bool neg=n<0;U a=U(neg?-n:n)*(U(1)<<p);U q=a/e.d,r=a%e.d;
 if(r>U(e.d)-r||(r==U(e.d)-r&&(q&1)))q++;
 if(q>uint64_t(INT64_MAX))return 1;v=neg?-int64_t(q):int64_t(q);return 0;
}
extern "C" int residual_propose(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,unsigned p,int8_t*Q,int8_t*K,double*QM,double*KM){
 if(!N||N>uint64_t(INT64_MAX)/3||p>=63)return 1;long double scale=ldexpl(1.L,p);std::vector<long double>g(C,0);
 for(uint64_t t=0;t<N;t++){auto e=E[t];if(!valid(e,C)||Y[t]>1)return 2;g[e.ctx]+=(long double)Y[t]-(long double)e.n1/e.d;}
 for(uint32_t c=0;c<C;c++)K[c]=sg(g[c]);
 std::fill(g.begin(),g.end(),0);S R=0,T=0;int64_t W=0;
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];long double r=(long double)y-(long double)e.n1/e.d;
  if(t)g[e.ctx]+=r*((long double)T-(long double)R*W/t)/(2*t*scale);
  int64_t v;if(residual_value(e,y,p,v))return 3;R+=v;T+=S(K[e.ctx])*v;W+=K[e.ctx];
 }
 for(uint32_t c=0;c<C;c++){Q[c]=sg(g[c]);QM[c]=double(fabsl(g[c]));}
 std::fill(g.begin(),g.end(),0);long double A=0,B=0;
 for(uint64_t t=N;t--;){auto e=E[t];unsigned y=Y[t];long double r=(long double)y-(long double)e.n1/e.d;
  int64_t v;if(residual_value(e,y,p,v))return 3;R-=v;g[e.ctx]+=(long double)v*A-B;
  if(t){long double h=r*Q[e.ctx]/(2*t*scale);A+=h;B+=h*(long double)R/t;}
 }
 for(uint32_t c=0;c<C;c++){K[c]=sg(g[c]);KM[c]=double(fabsl(g[c]));}
 return 0;
}
extern "C" int residual_refine(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,unsigned p,int8_t*Q,int8_t*K,int*changes){
 if(!N||N>uint64_t(INT64_MAX)/3||p>=63)return 1;long double scale=ldexpl(1.L,p);std::vector<long double>g(C,0);S R=0,T=0;int64_t W=0;
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];if(!valid(e,C)||y>1)return 2;long double r=(long double)y-(long double)e.n1/e.d;
  if(t)g[e.ctx]+=r*((long double)T-(long double)R*W/t)/(2*t*scale);
  int64_t v;if(residual_value(e,y,p,v))return 3;R+=v;T+=S(K[e.ctx])*v;W+=K[e.ctx];
 }
 int n=0;for(uint32_t c=0;c<C;c++)if(Q[c]&&g[c]&&Q[c]!=sg(g[c])){Q[c]=sg(g[c]);n++;}
 std::fill(g.begin(),g.end(),0);long double A=0,B=0;
 for(uint64_t t=N;t--;){auto e=E[t];unsigned y=Y[t];long double r=(long double)y-(long double)e.n1/e.d;
  int64_t v;if(residual_value(e,y,p,v))return 3;R-=v;g[e.ctx]+=(long double)v*A-B;
  if(t){long double h=r*Q[e.ctx]/(2*t*scale);A+=h;B+=h*(long double)R/t;}
 }
 for(uint32_t c=0;c<C;c++)if(K[c]&&g[c]&&K[c]!=sg(g[c])){K[c]=sg(g[c]);n++;}
 *changes=n;return 0;
}
extern "C" int residual_ratios(const Event*E,const uint8_t*Y,uint64_t N,uint32_t C,unsigned p,const int8_t*Q,const int8_t*K,uint64_t*A,uint64_t*B,int*outbits){
 if(!N||N>uint64_t(INT64_MAX)/3||p>=63)return 1;S R=0,T=0;int64_t W=0;int m=1;U scale=U(1)<<p;
 for(uint64_t t=0;t<N;t++){auto e=E[t];unsigned y=Y[t];if(!valid(e,C)||y>1||std::abs(int(Q[e.ctx]))>1||std::abs(int(K[e.ctx]))>1)return 2;
  if(!t)A[t]=B[t]=1;else{
   S D=2*S(t)+S(Q[e.ctx])*W,G=2*R+S(Q[e.ctx])*T;S v=(y?S(e.d)-e.n1:-S(e.n1));
   U b=U(D)*e.d*scale;if(b>UINT64_MAX/2||!b)return 4;
   S a=S(b)+v*G;if(a<0||U(a)>UINT64_MAX)return 5;
   A[t]=uint64_t(a);B[t]=uint64_t(b);m=std::max(m,std::max(bits(U(a)),bits(b)));
  }
  int64_t v;if(residual_value(e,y,p,v))return 3;R+=v;T+=S(K[e.ctx])*v;W+=K[e.ctx];
 }
 *outbits=m;return 0;
}
