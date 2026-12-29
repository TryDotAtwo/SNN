// A single time-invariant decoder, without a clock or past observations.
template<bool Back>
__global__ void forecast(int n,const Net*p,const float*f,const float*sample,float*out,Net*grad,float*df){
 int h=threadIdx.x%H,s=(blockIdx.x*blockDim.x+threadIdx.x)/H;
 if(s>=n)return;
 const auto&a=p->d;
 for(int k=0;k<K;k++){
  int j=s*K+k;
#ifdef SHD_MAST
  const int source=s*K+K-1,channel=k;
#else
  const int source=j,channel=0;
#endif
  float u=a.b[h];
  for(int i=0;i<D;i++)u+=a.a[h][i]*f[source*D+i];
  float v=activation(u),y=sumlane<H>(v*a.out[channel][h])+a.bias[channel];
  if constexpr(Back){
   float z=sample[s*(D+K)+D+k];
#ifdef SHD_MAST
   float e=(y-3*(z-.5f))/(n*K);
#else
   if(z<0)continue;
   float e=(y-3*(z-.5f))/(n*(sample[s*(D+K)+D]<0?2:K));
#endif
   if(!h)atomicAdd(&grad->d.bias[channel],e);
   atomicAdd(&grad->d.out[channel][h],e*v);
   float du=e*a.out[channel][h]*actgrad(u);
   atomicAdd(&grad->d.b[h],du);
   for(int i=0;i<D;i++){
    atomicAdd(&grad->d.a[h][i],du*f[source*D+i]);
    float d=sumlane<H>(du*a.a[h][i]);
    if(!h)df[source*D+i]+=d;
   }
  }else if(!h)out[j]=.5f+y/3;
 }
}
__global__ void gather_rate(int n,const float*spikes,float*f,const float*scale){
 int r=blockIdx.x*blockDim.x+threadIdx.x;
 if(r>=n*D)return;
 for(int k=0;k<K;k++)f[((r/D)*K+k)*D+r%D]=spikes[(k+4)*R+r]*(scale?scale[r]:1.f);
}
__global__ void scatter_rate(int n,const float*df,const shape::Region*roi,float*error,const float*scale){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=T*R)return;
 int r=i%R,k=i/R/2-4;
 error[i]=(r<n*D&&k>=0)?df[((r/D)*K+k)*D+r%D]*readout_gain*(scale?scale[r]:1.f)/(2.f*roi[r].cells):0;
}
