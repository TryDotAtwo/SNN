// SPDX-License-Identifier: Apache-2.0
// Accumulate a per-cell affine approximation to the teacher's state drive.
// Replay of the teacher is confined to the fitting population.
#include <cuda_fp16.h>
extern "C" __global__ void moments(const half *v,const half *trace,
    const float *x,const float *mixed,const float *kinetic,
    int n,int t,int cells,int banks,int subtract,double *out){
    int r=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cells)return;
    float l=__half2float(__float2half_rn(kinetic[i]));
    float theta=__half2float(__float2half_rn(kinetic[cells+i]));
    double sx=0.,sy=0.,xx=0.,xy=0.,yy=0.;
    float forced=0.f,teacher=0.f;
    int row=i/32,lane=i&31;
    for(int j=0;j<t;++j){
        long long a=(long long)r*t+j,b=a*cells+i;
        float delta=0.f;
        if(banks){
            float old=__half2float(__float2half_rn(mixed[a*32*banks+32*(row%banks)+lane]));
            float direct=__half2float(__float2half_rn(x[a*32+lane]));
            delta=(row&1)?direct-old:old-direct;
        }
        double response=(double)teacher*l+delta-__half2float(trace[b]);
        sx+=forced;sy+=response;xx+=(double)forced*forced;
        xy+=forced*response;yy+=response*response;
        float u=__half2float(v[b]);
        bool spike=u>=theta;
        forced=spike?0.f:u;
        teacher=(subtract && spike)?__half2float(__float2half_rn(u-theta)):forced;
    }
    double *p=out+(long long)r*cells*5+i;
    p[0]=sx;p[cells]=sy;p[2*cells]=xx;p[3*cells]=xy;p[4*cells]=yy;
}
