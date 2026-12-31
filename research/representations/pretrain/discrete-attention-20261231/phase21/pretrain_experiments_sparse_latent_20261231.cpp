// Positive implicit-default + sparse residual stochastic operators; actual CPU reference.
#include <cstdint>
#include <vector>
#include <cmath>
#include <cfenv>
#include <limits>
#include <algorithm>
#pragma STDC FENV_ACCESS ON
struct Edge{int s,j;double w;};
struct Operator{
 int S;bool sparse;std::vector<double> base,dense;std::vector<Edge> edges;
 void forward(const std::vector<double>&z,std::vector<double>&v)const{
  if(sparse){double c=0;for(int s=0;s<S;s++)c+=z[s]*base[s];std::fill(v.begin(),v.end(),c);for(auto e:edges)v[e.j]+=z[e.s]*e.w;}
  else {std::fill(v.begin(),v.end(),0.);for(int s=0;s<S;s++)for(int j=0;j<S;j++)v[j]+=z[s]*dense[(size_t)s*S+j];}
 }
 void backward(const std::vector<double>&b,std::vector<double>&v)const{
  if(sparse){double c=0;for(auto x:b)c+=x;for(int s=0;s<S;s++)v[s]=base[s]*c;for(auto e:edges)v[e.s]+=e.w*b[e.j];}
  else {for(int s=0;s<S;s++){double z=0;for(int j=0;j<S;j++)z+=dense[(size_t)s*S+j]*b[j];v[s]=z;}}
 }
 uint64_t work()const{return sparse?S+edges.size():uint64_t(S)*S;}
};
static bool norm(const uint8_t*q,int rows,int cols,std::vector<double>&p){
 p.resize((size_t)rows*cols);for(int i=0;i<rows;i++){
  uint64_t den=0;for(int j=0;j<cols;j++){if(q[(size_t)i*cols+j]>15)return false;den+=uint64_t(1)<<q[(size_t)i*cols+j];}
  if(!den||den>(1ULL<<53))return false;for(int j=0;j<cols;j++)p[(size_t)i*cols+j]=double(uint64_t(1)<<q[(size_t)i*cols+j])/double(den);
 }return true;
}
static bool ok(double x){return std::isfinite(x)&&x>=std::ldexp(1.0,-400)&&x<=2.;}
struct Model{
 int S,K,C;std::vector<double>E,G,pi;std::vector<Operator>A;
 bool build(const uint8_t*eq,const uint8_t*gq,const uint8_t*tq,const uint8_t*piq,int k,int s,int c){
  S=s;K=k;C=c;if(!norm(eq,S,K,E)||!norm(gq,K,C,G)||!norm(piq,1,S,pi))return false;
  auto coeff=[](double z){return std::isfinite(z)&&z>=std::ldexp(1.0,-32)&&z<=1.;};
  for(auto z:E)if(!coeff(z))return false;for(auto z:G)if(!coeff(z))return false;for(auto z:pi)if(!coeff(z))return false;
  std::vector<double>d((size_t)C*S);std::vector<std::vector<Edge>>res(C);
  for(int o=0;o<C;o++)for(int i=0;i<S;i++){
   uint64_t Z=0;auto q=tq+((size_t)o*S+i)*S;for(int j=0;j<S;j++){if(q[j]>15)return false;Z+=1ULL<<q[j];}
   if(!Z||Z>(1ULL<<53))return false;d[o*S+i]=1./double(Z);if(!coeff(d[o*S+i]))return false;
   for(int j=0;j<S;j++)if(q[j])res[o].push_back({i,j,double((1ULL<<q[j])-1)/double(Z)});
  }
  A.reserve(K);std::vector<double>R((size_t)S*S);
  for(int x=0;x<K;x++){
   Operator op;op.S=S;op.base.assign(S,0.);std::fill(R.begin(),R.end(),0.);
   for(int o=0;o<C;o++){
    double w=G[x*C+o];for(int i=0;i<S;i++)op.base[i]+=w*d[o*S+i];
    for(auto e:res[o])R[(size_t)e.s*S+e.j]+=w*e.w;
   }
   for(auto z:op.base)if(!(std::isfinite(z)&&z>=std::ldexp(1.0,-64)&&z<=2.))return false;
   size_t count=0;for(auto z:R){if(z){if(!(std::isfinite(z)&&z>=std::ldexp(1.0,-64)&&z<=2.))return false;count++;}}
   op.sparse=size_t(S)+count<size_t(S)*S;
   if(op.sparse){op.edges.reserve(count);for(int i=0;i<S;i++)for(int j=0;j<S;j++)if(R[(size_t)i*S+j])op.edges.push_back({i,j,R[(size_t)i*S+j]});}
   else {op.dense.resize(R.size());for(int i=0;i<S;i++)for(int j=0;j<S;j++)op.dense[(size_t)i*S+j]=op.base[i]+R[(size_t)i*S+j];}
   A.push_back(std::move(op));
  }return true;
 }
 void stats(const uint16_t*x,int64_t N,uint64_t*out)const{
  out[0]=out[1]=out[2]=out[3]=out[4]=0;
  for(auto&v:A){out[0]+=v.sparse;out[1]+=v.edges.size();out[4]+=v.base.size()*8+v.dense.size()*8+v.edges.size()*sizeof(Edge);}
  for(int64_t i=0;i<N;i++){out[2]+=A[x[i]].sparse;out[3]+=A[x[i]].work();}
 }
};
extern "C" int sparse_score(const uint8_t*eq,const uint8_t*gq,const uint8_t*tq,const uint8_t*piq,const uint16_t*x,int64_t N,int DOC,int K,int S,int C,uint64_t*mant,int64_t*exps,uint64_t*stats){
 if(!std::numeric_limits<double>::is_iec559||std::fegetround()!=FE_TONEAREST||N%DOC||S<1||K<1||C<1||S>1000||K>256||C>1000)return 1;
 Model m;if(!m.build(eq,gq,tq,piq,K,S,C))return 2;for(int64_t i=0;i<N;i++)if(x[i]>=K)return 3;m.stats(x,N,stats);
 std::vector<double>f(S),z(S),v(S);
 for(int64_t d=0;d<N/DOC;d++){
  f=m.pi;int64_t shift=0;
  for(int t=0;t<DOC;t++){
   int k=x[d*DOC+t];for(int s=0;s<S;s++){if(!ok(f[s]))return 4;z[s]=f[s]*m.E[s*K+k];}
   m.A[k].forward(z,v);double sum=0.;for(auto q:v){if(!(std::isnormal(q)&&q>0))return 5;sum+=q;}
   int e=0;double h=std::frexp(sum,&e);if(!(h>=.5&&h<1.))return 6;
   for(int j=0;j<S;j++){f[j]=std::ldexp(v[j],-e);if(!ok(f[j]))return 7;}shift+=e;
  }
  double sum=0.;for(auto q:f)sum+=q;int e=0;double h=std::frexp(sum,&e);if(!(h>=.5&&h<1.))return 8;
  mant[d]=(uint64_t)std::ldexp(h,53);exps[d]=shift+e-53;
 }return 0;
}
extern "C" int sparse_fb(const uint8_t*eq,const uint8_t*gq,const uint8_t*tq,const uint8_t*piq,const uint16_t*x,int64_t N,int DOC,int K,int S,int C,double*U,double*V,double*pc,double*loss,uint64_t*stats){
 if(N%DOC||S<1||K<1||C<1||S>1000||K>256||C>1000)return 1;
 Model m;if(!m.build(eq,gq,tq,piq,K,S,C))return 2;for(int64_t i=0;i<N;i++)if(x[i]>=K)return 3;m.stats(x,N,stats);
 std::vector<double>f(S),z(S),v(S),b(S),tmp(S),before((size_t)DOC*S),scale(DOC);std::fill(pc,pc+S,0.);*loss=0.;
 for(int64_t d=0;d<N/DOC;d++){
  f=m.pi;for(int t=0;t<DOC;t++){
   int k=x[d*DOC+t];for(int s=0;s<S;s++){before[t*S+s]=f[s];z[s]=f[s]*m.E[s*K+k];}
   m.A[k].forward(z,v);double q=0.;for(auto u:v)q+=u;if(!(std::isfinite(q)&&q>0))return 4;scale[t]=q;*loss-=std::log2(q);
   for(int j=0;j<S;j++)f[j]=v[j]/q;
  }
  std::fill(b.begin(),b.end(),1.);
  for(int t=DOC-1;t>=0;t--){
   int k=x[d*DOC+t];int64_t row=(d*DOC+t)*S;for(int s=0;s<S;s++){U[row+s]=before[t*S+s]*m.E[s*K+k]/scale[t];V[row+s]=b[s];}
   m.A[k].backward(b,tmp);for(int s=0;s<S;s++){b[s]=m.E[s*K+k]*tmp[s]/scale[t];if(!(std::isfinite(b[s])&&b[s]>0))return 5;}
  }
  for(int s=0;s<S;s++)pc[s]+=m.pi[s]*b[s];
 }return 0;
}
