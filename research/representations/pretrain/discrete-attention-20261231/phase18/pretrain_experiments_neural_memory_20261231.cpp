// CPU native count kernels; exact integer histories, surrogate split ranking only.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <array>
#include <limits>
#include <cstring>
extern "C" void rank_splits(const int8_t* f,int64_t n,int D,const int32_t* docs,const uint8_t* y,const double* p,int alpha,double* out){
    // f is feature-major D×n; observations sorted by physical doc/time.
    for(int j=0;j<D;j++){
        bool seen[15]={};
        auto v=f+(int64_t)j*n;
        for(int64_t i=0;i<n;i++)seen[(int)v[i]+7]=true;
        bool later=false;
        for(int k=14;k>=0;k--){
            if(k==14){later=seen[k];continue;}
            int t=k-7;double g=-std::numeric_limits<double>::infinity();
            if(seen[k] && later){
                int32_t cnt[2][256]={};int32_t tot[2]={};int32_t doc=-1;g=0.;
                for(int64_t i=0;i<n;i++){
                    if(docs[i]!=doc){doc=docs[i];std::memset(cnt,0,sizeof cnt);tot[0]=tot[1]=0;}
                    int b=v[i]>t;int c=cnt[b][y[i]],m=tot[b];
                    if(m){g+=c?std::log2((c/p[i]+alpha)/(m+alpha)):std::log2((double)alpha/(m+alpha));}
                    cnt[b][y[i]]++;tot[b]++;
                }
            }
            out[j*14+k]=g;later|=seen[k];
        }
    }
}
static inline int distance(const uint64_t*a,const uint64_t*b,int W){
    int d=0;
    constexpr uint64_t lo=0x1111111111111111ULL;
    for(int j=0;j<W;j++){uint64_t z=a[j]^b[j];z|=z>>2;z|=z>>1;d+=__builtin_popcountll(z&lo);}
    return d;
}
extern "C" void radial_stats(const uint64_t* k,int64_t N,int W,int H,int M,const uint8_t*y,int32_t* all,int32_t* hit){
    // Full causal history in current physical memory block. Current target used only to score matching labels.
    for(int64_t t=0;t<N;t++){
        int64_t start=t/M*M;auto row=all+t*(H+1);auto same=hit+t*(H+1);auto q=k+t*W;
        for(int64_t i=start;i<t;i++){
            int d=distance(q,k+i*W,W);row[d]++;same[d]+=(y[t]==y[i]);
        }
    }
}
