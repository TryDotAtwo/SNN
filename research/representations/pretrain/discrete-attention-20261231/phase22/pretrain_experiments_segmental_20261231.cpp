// SGM1 latent variable segment DP, positive long-double complete + censored raw-prefix paths.
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cfenv>
using ld=long double;
static constexpr int DOC=256;
static bool normal(ld x){return std::isnormal(x)&&x>0&&x<2;}
static bool norm(const uint8_t*q,int rows,int cols,std::vector<ld>&p){
 p.resize((size_t)rows*cols);for(int i=0;i<rows;i++){
  uint64_t z=0;for(int j=0;j<cols;j++){if(q[(size_t)i*cols+j]>15)return false;z+=1ULL<<q[(size_t)i*cols+j];}
  if(!z)return false;for(int j=0;j<cols;j++)p[(size_t)i*cols+j]=(ld)(1ULL<<q[(size_t)i*cols+j])/(ld)z;
 }return true;
}
extern "C" int seg_run(const uint8_t*eq,const uint8_t*rq,const uint8_t*mq,const uint8_t*pq,
 const int64_t*off,const uint16_t*tok,const uint16_t*len,const uint64_t*bn,int64_t N,int S,int V,int D,
 uint64_t*mant,int64_t*exp,double*ec,double*rc,double*mc,double*pc,double*dc){
 if(!std::numeric_limits<ld>::is_iec559||std::numeric_limits<ld>::digits!=64||std::fegetround()!=FE_TONEAREST||N%D||D<1||D>DOC||S<1||S>256||V<1||V>65535)return 1;
 std::vector<ld>E,R,M,P;if(!norm(eq,S,V,E)||!norm(rq,V,S,R)||!norm(mq,V,2,M)||!norm(pq,1,S,P))return 2;
 const bool fit=ec!=nullptr;
 std::vector<ld>A((size_t)D*S),B((size_t)D*S),w(S),lo(S),te((size_t)S*V),tr((size_t)V*S),tm((size_t)V*2),tp(S),use(V);
 for(int64_t d=0;d<N/D;d++){
  std::fill(A.begin(),A.end(),0);std::copy(P.begin(),P.end(),A.begin());ld Z=0;
  for(int i=0;i<D;i++){
   int64_t k=d*D+i;ld* a=&A[(size_t)i*S];for(int s=0;s<S;s++)if(!normal(a[s]))return 3;
   for(auto e=off[k];e<off[k+1];e++){
    int t=tok[e],l=len[e];if(t>=V||l>D-i)return 4;int j=i+l;ld c=t?1:std::ldexp((ld)bn[k],-64);
    if(!normal(c))return 5;ld W=0;
    for(int s=0;s<S;s++){ld p=E[(size_t)s*V+t]*c;if(!normal(p))return 6;w[s]=a[s]*p;if(!normal(w[s]))return 6;W+=w[s];}
    if(!normal(W))return 6;
    if(!l||j==D){Z+=W;continue;}
    ld v=W*M[(size_t)t*2+1];if(!normal(v))return 7;ld*b=&A[(size_t)j*S];
    for(int s=0;s<S;s++){ld u=w[s]*M[(size_t)t*2],q=v*R[(size_t)t*S+s];if(!normal(u)||!normal(q))return 7;b[s]+=u+q;}
   }
  }
  if(!normal(Z))return 8;int h=0;ld u=std::frexp(Z,&h);mant[d]=(uint64_t)std::ldexp(u,64);exp[d]=h-64;
  if(!fit)continue;
  std::fill(B.begin(),B.end(),0);std::fill(use.begin(),use.end(),0);
  for(int i=D-1;i>=0;i--){
   int64_t k=d*D+i;ld* a=&A[(size_t)i*S];ld* b=&B[(size_t)i*S];
   for(auto e=off[k];e<off[k+1];e++){
    int t=tok[e],l=len[e],j=i+l;ld c=t?1:std::ldexp((ld)bn[k],-64),W=0;
    for(int s=0;s<S;s++){lo[s]=E[(size_t)s*V+t]*c;w[s]=a[s]*lo[s];W+=w[s];}
    if(!l||j==D){for(int s=0;s<S;s++){ld v=w[s]/Z;te[(size_t)s*V+t]+=v;use[t]+=v;b[s]+=lo[s];};continue;}
    ld* z=&B[(size_t)j*S];ld RZ=0,keep=0;for(int s=0;s<S;s++)RZ+=R[(size_t)t*S+s]*z[s];
    ld kr=M[(size_t)t*2],re=M[(size_t)t*2+1],v=re*RZ;
    for(int s=0;s<S;s++){
     ld f=kr*z[s]+v,q=w[s]*f/Z;te[(size_t)s*V+t]+=q;use[t]+=q;b[s]+=lo[s]*f;
     ld q2=re*W*R[(size_t)t*S+s]*z[s]/Z;tr[(size_t)t*S+s]+=q2;tm[(size_t)t*2+1]+=q2;keep+=w[s]*kr*z[s]/Z;
    }
    tm[(size_t)t*2]+=keep;
   }
  }
  for(int s=0;s<S;s++)tp[s]+=P[s]*B[s]/Z;
  for(int t=0;t<V;t++)dc[d*V+t]=(double)use[t];
 }
 if(fit){for(size_t i=0;i<te.size();i++)ec[i]=(double)te[i];for(size_t i=0;i<tr.size();i++)rc[i]=(double)tr[i];for(size_t i=0;i<tm.size();i++)mc[i]=(double)tm[i];for(int s=0;s<S;s++)pc[s]=(double)tp[s];}
 return 0;
}
