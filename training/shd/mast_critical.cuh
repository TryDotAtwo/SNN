__global__ void replicate_sample(float*);
static int critical_mode=0;
static unsigned *trace_buf,*ref_buf,*crit_stats;
// 1,2: live control and single CUDA spike. 3: replay control.
// 4,5: one silent CUDA/Tensor cell per warp, independent under replay.
__global__ void perturb(unsigned*s,int mode,unsigned*stats){
 int w=blockIdx.x,l=threadIdx.x;
 if(mode==2&&w!=0)return;
 int pos=w*1920+(mode==5?0:1536);
 int n=mode==5?1536:384;
 for(int j=0;j<n;j+=32){
  unsigned mask=__ballot_sync(~0u,!s[pos+j+l]);
  if(mask){if(l==__ffs(mask)-1){s[pos+j+l]=1;atomicAdd(stats+256*5,1u);}return;}
 }
}
__global__ void compare_spikes(const half*t,full_shd::Thresholds cut,unsigned*ref,unsigned*stats,int mode){
 int w=blockIdx.x,k=blockIdx.y;unsigned a=0,b=0,fire=0;
 for(int j=threadIdx.x;j<1920;j+=128){
  int c=w*1920+j,idx=k*shape::neurons+c;
  unsigned mask=__ballot_sync(~0u,__half2float(t[idx])>=full_shd::threshold_float(cut,full_shd::threshold_module(c)));
  if(!(j%32)){
   if(mode==-1)ref[idx/32]=mask;
   else{
    unsigned count=__popc(mask^ref[idx/32]);
    if(j<1536)a+=count;else b+=count;
   }
   fire+=__popc(mask);
  }
 }
 __shared__ unsigned hits;
 if(!threadIdx.x)hits=0;
 __syncthreads();
 auto dst=stats+k*5;
 if(a+b){atomicAdd(&hits,a+b);atomicAdd(dst,a);atomicAdd(dst+1,b);if(w)atomicAdd(dst+2,a+b);}
 if(fire)atomicAdd(dst+4,fire);
 __syncthreads();
 if(!threadIdx.x&&hits)atomicAdd(dst+3,1u);
}
constexpr int mods=552*24;
void tune_critical(std::vector<float>&state,int id){
 float*th=state.data()+parameters,*leak=th+mods,*reset=leak+mods;
 if(!id)return;
 for(int j=0;j<mods;j++){
  if(id<=3||id==6)leak[j]=id==1?.95f:id==2?.98f:.995f;
  if(id==4||id==6)th[j]*=.85f;
  if(id==5)th[j]*=1.15f;
  if(id>=7&&id<=10)th[j]*=1.5f+.5f*(id-7);
  if(id>=11&&id<=15)leak[j]=.85f-.05f*(id-11);
  if(id>=16)th[j]*=(id==16||id>=29)?4.f:id<=22?2.f:1.f;
  th[j]=std::clamp(th[j],.25f,4.f);
 }
 if(id<=3||id==6)std::fill_n(reset,998,.8f);
 if(id>=17){
  float scale=.9f-.1f*((id-17)%6);
  for(int i=0;i<shape::parameters;i++){
   int l=i%shape::slab_stride;
   if(l<shape::tensor_bias_offset||(l>=shape::cuda_weight_offset&&l<shape::cuda_bias_offset)||l>=shape::cuda_return_offset)state[i]*=scale;
  }
 }
}
int critical_run(ChaosNative&net,float*x,float*y,float*p){
 Device<unsigned> trace(8*full_shd::transport_observation_words(T)),ref(256*shape::neurons/32),stat(1281);
 trace_buf=trace.get();ref_buf=ref.get();crit_stats=stat.get();
 auto base=net.state();auto&v=chaos::mast().rows[1];
 for(int id=0;id<=(getenv("FINAL_ONLY")?0:34);id++){
  auto state=base;tune_critical(state,id);net.restore(state);
  printf("config %d th %g leak %g reset %g\n",id,state[parameters],state[parameters+mods],state[parameters+2*mods]);
  for(int start=0,end;start<int(v.size());start=end){
   end=start+1;while(end<int(v.size())&&v[start].id==v[end].id)end++;
   int first=(start+end)/2;
   if(first+12>end)continue;
   for(int mode:{-1,1,2,3,4,5}){
    critical_mode=mode;stat.zero();
    for(int i=mode==-1?0:4;i<12;i++){
     float buf[28]{};
     for(int j=0;j<16;j++)buf[j]=.5+(v[first+i].a[j]-chaos::mast().mean[j])/chaos::mast().scale[j];
     CUDA_CHECK(cudaMemcpy(x,buf,sizeof(buf),cudaMemcpyHostToDevice));
     replicate_sample<<<7,256>>>(x);
     net.continuous(i,x,y,p,nullptr);
    }
    unsigned z[1281];stat.download(z,1281);
    for(int k=0;k<256;k++){
     auto b=z+5*k;
     printf("imp %d %d %d %u %d %u %u %u %u %u\n",id,v[start].id,mode,z[1280],k+1,b[0],b[1],b[2],b[3],b[4]);
    }
   }
  }
 }
 return 0;
}
__global__ void critical_prior(float*w,const float*prior){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<2*mods+998)w[i]+=.02f*(prior[i]-w[i]);
}
