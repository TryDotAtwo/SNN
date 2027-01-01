// Exact bounded integer IRP1 feature replay, caller's source arrays only.
// Generic recurrence; sparse FIR ring specialisation; no raw file access.
#include <cstdint>
#include <vector>
#include <limits>
#include <algorithm>
#include <new>
#include <chrono>
extern "C" int ir_logits(const uint8_t* y,uint64_t N,const uint32_t* lo,const uint32_t* hi,
 uint64_t stride,uint64_t off,const uint64_t* channels,const uint8_t* labels,uint64_t m,
 uint64_t M,uint64_t r,uint64_t K,const int64_t* a,uint64_t d,
 const uint64_t* row,const uint64_t* col,const int64_t* val,uint64_t E,uint64_t n,
 int64_t* out,double seconds){
 try{
 if(!m||!r||!d||!n||!M||M>(1ull<<30)||((1ull<<30)%M)||K<M||K>INT64_MAX||
    r>SIZE_MAX/m||N>SIZE_MAX/n||seconds<=0||off>stride||N>stride-off)return 1;
 auto stop=std::chrono::steady_clock::now()+std::chrono::duration<double>(seconds);
 uint64_t size=r*m,start=0,q=(1ull<<30)/M;bool FIR=true;
 for(uint64_t j=0;j<r;j++)if(a[j])FIR=false;
 for(uint64_t z=0;z<E;z++)if(row[z]>=size||col[z]>=n)return 1;
 std::vector<int64_t>S(size,0),x(m);std::vector<__int128> g(n);
 for(uint64_t t=0;t<N;t++){
  if(std::chrono::steady_clock::now()>=stop)return 2;
  std::fill(g.begin(),g.end(),0);
  for(uint64_t z=0;z<E;z++){
   uint64_t p=row[z];
   if(FIR){uint64_t j=p/m,i=p%m;p=((start+j)%r)*m+i;}
   g[col[z]]+=(__int128)val[z]*S[p];
  }
  for(uint64_t j=0;j<n;j++){if(g[j]<INT64_MIN||g[j]>INT64_MAX)return 3;out[t*n+j]=(int64_t)g[j];}
  for(uint64_t i=0;i<m;i++){
   uint64_t k=channels[i]*stride+(off+t),l=0,h=0;
   // M=1 follows from actual full support of the unchanged DGR raw law.
   if(M>1){l=lo[k]/q;h=hi[k]/q;if(l!=h)return 4;}
   x[i]=(int64_t)(y[t]==labels[i] ? M : 0)-(int64_t)l;
  }
  if(FIR){start=(start+r-1)%r;for(uint64_t i=0;i<m;i++)S[start*m+i]=x[i];}
  else{
   // Iterate coordinate i independently so old oldest S is retained.
   for(uint64_t i=0;i<m;i++){int64_t old=S[(r-1)*m+i];
    for(uint64_t j=r;j-->0;){
     int64_t v=j?S[(j-1)*m+i]:x[i];
     __int128 z=(__int128)a[j]*old;
     __int128 u=z/(__int128)d;if(z<0&&z%d) --u;u+=v;
     if(u> (__int128)K)u=K;if(u< -(__int128)K)u=-(__int128)K;
     S[j*m+i]=(int64_t)u;
    }
   }
  }
 }
 return 0;
 }catch(const std::bad_alloc&){return 5;}catch(...){return 6;}
}
