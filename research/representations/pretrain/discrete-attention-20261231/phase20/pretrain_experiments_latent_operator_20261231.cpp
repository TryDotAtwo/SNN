// Independently certified positive IEEE binary64 observed sequence marginal.
#include <cstdint>
#include <vector>
#include <cmath>
#include <cfenv>
#include <limits>
#include <algorithm>
#pragma STDC FENV_ACCESS ON
static bool ok(double x){return std::isfinite(x)&&x>=std::ldexp(1.0,-400)&&x<=2.0;}
static bool norm(const uint8_t*q,int rows,int cols,std::vector<double>&p){
 p.resize((size_t)rows*cols);
 for(int i=0;i<rows;i++){
  uint64_t den=0;for(int j=0;j<cols;j++){if(q[i*cols+j]>15)return false;den+=uint64_t(1)<<q[i*cols+j];}
  if(!den || den>(uint64_t(1)<<53))return false;
  for(int j=0;j<cols;j++)p[i*cols+j]=double(uint64_t(1)<<q[i*cols+j])/double(den);
 }
 return true;
}
extern "C" int score_model(const uint8_t*eq,const uint8_t*gq,const uint8_t*tq,const uint8_t*piq,
 const uint16_t*x,int64_t N,int DOC,int K,int S,int C,uint64_t*mant,int64_t*exps){
 if(!std::numeric_limits<double>::is_iec559||std::fegetround()!=FE_TONEAREST||N%DOC||S<1||K<1||C<1||S>65535||K>65535||C>65535)return 1;
 std::vector<double>E,G,T,pi,A((size_t)K*S*S,0.);
 if(!norm(eq,S,K,E)||!norm(gq,K,C,G)||!norm(tq,C*S,S,T)||!norm(piq,1,S,pi))return 2;
 // Exact rationals all positive, denominator <=65535*2^15, hence converted >2^-32.
 for(double z:E)if(!(z>=std::ldexp(1.0,-32)&&z<=1.))return 3;
 for(double z:G)if(!(z>=std::ldexp(1.0,-32)&&z<=1.))return 3;
 for(double z:T)if(!(z>=std::ldexp(1.0,-32)&&z<=1.))return 3;
 for(int k=0;k<K;k++)for(int o=0;o<C;o++){
  double g=G[k*C+o];auto a=A.data()+(size_t)k*S*S;auto t=T.data()+(size_t)o*S*S;
  for(int64_t j=0;j<(int64_t)S*S;j++)a[j]+=g*t[j];
 }
 for(double z:A)if(!(std::isfinite(z)&&z>=std::ldexp(1.0,-64)&&z<=2.))return 4;
 std::vector<double>f(S),v(S);
 for(int64_t d=0;d<N/DOC;d++){
  f=pi;int64_t shift=0;
  for(int t=0;t<DOC;t++){
   int k=x[d*DOC+t];if(k>=K)return 5;
   std::fill(v.begin(),v.end(),0.);
   auto a=A.data()+(size_t)k*S*S;
   for(int i=0;i<S;i++){
    if(!ok(f[i]))return 6;
    // Products normal: f>=2^-400, E>=2^-32, A>=2^-64.
    double z=f[i]*E[i*K+k];
    for(int j=0;j<S;j++)v[j]+=z*a[(size_t)i*S+j];
   }
   double sum=0.;for(auto z:v){if(!(std::isnormal(z)&&z>0))return 7;sum+=z;}
   int e=0;double m=std::frexp(sum,&e);if(!(m>=0.5&&m<1.))return 8;
   for(int j=0;j<S;j++){f[j]=std::ldexp(v[j],-e);if(!ok(f[j]))return 9;}shift+=e;
  }
  double sum=0.;for(double z:f)sum+=z;
  int e=0;double m=std::frexp(sum,&e);
  if(!(m>=0.5&&m<1.))return 10;
  mant[d]=static_cast<uint64_t>(std::ldexp(m,53));exps[d]=shift+e-53;
 }
 return 0;
}
