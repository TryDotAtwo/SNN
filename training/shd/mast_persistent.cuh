#include "mast_link.cuh"
constexpr int P=25+124;
struct Example{double z[P],delta[4],us;};
struct Fit{
 int n=0;double w[P][4]{};
 void apply(const Example&e,double*y)const{
  for(int j=0;j<n;j++)for(int k=0;k<4;k++)y[k]+=e.z[j]*w[j][k];
 }
 double error(const std::vector<Example>&v)const{
  double a=0;
  for(auto&e:v){double y[4]{};apply(e,y);for(int k=0;k<4;k++)a+=fabs(e.delta[k]-y[k]);}
  return a/(4*v.size());
 }
};
Fit train_delta(const std::vector<Example>&v,const std::vector<Example>&val,int n){
 double g[P][P]{},b[P][4]{};
 for(auto&e:v)for(int i=0;i<n;i++){
  for(int j=0;j<=i;j++)g[i][j]+=e.z[i]*e.z[j];
  for(int k=0;k<4;k++)b[i][k]+=e.z[i]*e.delta[k];
 }
 Fit best;double low=1e99;
 for(double reg:{1e-6,1e-4,.01,1.,100.}){
  Fit f;f.n=n;double l[P][P]{};
  for(int i=0;i<n;i++){
   for(int j=0;j<=i;j++){
    double a=g[i][j]+(i==j&&i?reg*(1+g[i][i]):0);
    for(int t=0;t<j;t++)a-=l[i][t]*l[j][t];
    l[i][j]=i==j?sqrt(a):a/l[j][j];
   }
   for(int k=0;k<4;k++){
    double a=b[i][k];for(int t=0;t<i;t++)a-=l[i][t]*f.w[t][k];
    f.w[i][k]=a/l[i][i];
   }
  }
  for(int i=n-1;i>=0;i--)for(int k=0;k<4;k++){
   for(int j=i+1;j<n;j++)f.w[i][k]-=l[j][i]*f.w[j][k];
   f.w[i][k]/=l[i][i];
  }
  double err=f.error(val);if(err<low){low=err;best=f;}
 }
 printf("features %d val %.6f\n",n,low);return best;
}
#ifndef SHD_PROBE
__global__ void mast_gain(float*d,const float*p,const float*g){
 int i=threadIdx.x+blockIdx.x*blockDim.x;if(i<3968)d[i]=p[i]*g[(i/4)%bands];
}

template<class Launch>void mast_live(Launch launch,unsigned*coeff,const float*p,const float*g){
 using Clock=std::chrono::steady_clock;
 MastLink *h,*q;
 CUDA_CHECK(cudaHostAlloc(&h,sizeof(*h),cudaHostAllocMapped));
 CUDA_CHECK(cudaHostGetDevicePointer(&q,h,0));
 mast_gain<<<16,256>>>((float*)coeff,p,g);
 CUDA_CHECK(cudaDeviceSynchronize());
 auto&m=chaos::mast();std::vector<Example> data[3];Fit base,history,full;
 double mae=0;
 for(int part=0;part<3;part++){
  auto&v=m.rows[part];data[part].resize(v.size());
  for(int start=0,end;start<int(v.size());start=end){
   end=start+1;while(end<int(v.size())&&v[end].id==v[start].id)end++;
   *h={};launch(q,end-start);
   for(int i=start;i<end;i++){
    auto begin=Clock::now();auto &e=data[part][i];auto a=v[i].a;
    e.z[0]=1;
    for(int j=0;j<16;j++)h->x[j]=.5+(e.z[1+j]=(a[j]-m.mean[j])/m.scale[j]);
    unsigned step=i-start+1;
    __atomic_store_n(&h->ready,step,__ATOMIC_RELEASE);
    for(int k=0;k<4;k++){
     e.z[17+k]=(a[20+k]-m.mean[16+k])/m.scale[16+k];
     e.z[21+k]=i==start?0:a[20+k]-v[i-1].a[20+k];
    }
    for(int b=0;b<46;b++)while(__atomic_load_n(h->done+b,__ATOMIC_ACQUIRE)<step){
     if(Clock::now()-begin>std::chrono::seconds(4)){
      fprintf(stderr,"timeout %d %d %s\n",i,b,cudaGetErrorString(cudaStreamQuery(nullptr)));std::_Exit(3);
     }
    }
    for(int c=0;c<62;c++)for(int t=0;t<2;t++){
     int count=0;for(int j=16*c;j<16*c+16;j++)count+=__builtin_popcount(h->bits[t][j]);
     e.z[25+2*c+t]=count/480.;
    }
    double y[4];for(int k=0;k<4;k++)y[k]=a[20+k];
    full.apply(e,y);
    e.us=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
    for(int k=0;k<4;k++){e.delta[k]=a[16+k]-a[20+k];mae+=fabs(y[k]-a[16+k]);}
   }
   __atomic_store_n(&h->ready,unsigned(end-start+1),__ATOMIC_RELEASE);
   CUDA_CHECK(cudaDeviceSynchronize());
   printf("shot %d end %d\n",v[start].id,end);
  }
  if(part==1){
   base=train_delta(data[0],data[1],21);history=train_delta(data[0],data[1],25);full=train_delta(data[0],data[1],P);mae=0;
  }
 }
 auto &d=data[2];std::vector<double> times;int late=0,slow=0;double spikes=0;
 for(auto&e:d){times.push_back(e.us);late+=e.us>100;slow+=e.us>250;for(int j=25;j<P;j++)spikes+=e.z[j];}
 std::sort(times.begin(),times.end());
 printf("MAE V hold %.6f sensors+current %.6f history %.6f history+spikes %.6f activity %.6f\n",Fit{}.error(d),base.error(d),history.error(d),mae/(4*d.size()),spikes/(124*d.size()));
 printf("us median %.3f p99 %.3f misses100 %d misses250 %d n %zu\n",times[d.size()/2],times[d.size()*99/100],late,slow,d.size());
 CUDA_CHECK(cudaFreeHost(h));
 // Gate by the previous observed transition only. Evaluate the first two
 // positions of each shot with persistence before cadence is available.
 for(int s=0;s<3;s++){
  auto&v=m.rows[s];auto&u=data[s];size_t pos=0;int missed=0;double skip=0,cross=0,var=0;
  for(int i=0;i<int(v.size());i++){
   bool eligible=i>=2 && v[i].id==v[i-2].id;
   if(eligible)for(int k=0;k<4;k++)if(u[i].z[21+k]!=0)eligible=false;
   if(!eligible){
    double err=0;for(double a:u[i].delta)err+=fabs(a);
    missed+=err>0;skip+=err;continue;
   }
   for(int k=0;k<4;k++){
    double prev=v[i-1].a[20+k]-v[i-2].a[20+k];
    cross+=prev*u[i].delta[k];var+=prev*prev;u[i].z[21+k]=prev;
   }
   u[pos++]=u[i];
  }
  printf("phase %d kept %zu skippedChanges %d skippedSum %.4f lag2 %.6f\n",s,pos,missed,skip,cross/var);
  u.resize(pos);
 }
 base=train_delta(data[0],data[1],21);history=train_delta(data[0],data[1],25);full=train_delta(data[0],data[1],P);
 printf("eligible MAE hold %.6f sensors %.6f history %.6f +spikes %.6f\n",Fit{}.error(d),base.error(d),history.error(d),full.error(d));
 for(auto&u:data)for(auto&e:u)for(int k=0;k<4;k++){
  e.delta[k]+=e.z[17+k]*m.scale[16+k];
  e.z[17+k]=e.z[21+k]=0;
 }
 base=train_delta(data[0],data[1],17);full=train_delta(data[0],data[1],P);
 printf("absolute eligible MAE sensors %.6f +spikes %.6f\n",base.error(d),full.error(d));
}
#endif
