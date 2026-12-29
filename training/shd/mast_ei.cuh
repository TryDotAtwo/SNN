__global__ void replicate_sample(float*);
static bool ei_record=false;
static int ei_frame;
static unsigned char*ei_cells;
static unsigned*ei_sums;
constexpr int ei_frames=64;
__global__ void ei_count(const half*tape,full_shd::Thresholds cut,unsigned char*counts,unsigned*sums){
 int w=blockIdx.x,t=blockIdx.y;
 unsigned hits=0;
 for(int j=threadIdx.x;j<1920;j+=128){
  int c=w*1920+j,i=t*shape::neurons+c;
  unsigned s=__half2float(tape[i])>=full_shd::threshold_float(cut,full_shd::threshold_module(c));
  counts[i]+=s;hits+=s;
 }
 hits=__reduce_add_sync(~0u,hits);
 if(!(threadIdx.x%32))atomicAdd(sums+t*552+w,hits);
}
__global__ void ei_variance(const unsigned char*counts,unsigned*partial){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int s=i<shape::neurons*T?counts[i]:0;
 unsigned v=__reduce_add_sync(~0u,unsigned(s*(ei_frames-s)));
 if(!(threadIdx.x%32))partial[i/32]=v;
}
int ei_run(ChaosNative&net,float*x,float*y,float*p){
 constexpr int cells=shape::neurons*T;
 Device<unsigned char> freq(cells);
 Device<unsigned> sums(ei_frames*T*552),var(cells/32);
 std::vector<unsigned> h(ei_frames*T*552),vi(cells/32);
 auto&m=chaos::mast();auto&rows=m.rows[2];
 ei_record=true;ei_cells=freq.get();ei_sums=sums.get();
 double all[5]={};
 for(int lo=0,hi;lo<int(rows.size());lo=hi){
  hi=lo+1;while(hi<int(rows.size())&&rows[hi].id==rows[lo].id)hi++;
  int start=(lo+hi)/2;
  if(start+ei_frames>hi)throw std::runtime_error("short MAST shot");
  sums.zero();freq.zero();
  for(int i=lo;i<start+ei_frames;i++){
   float input[28]{};
   for(int j=0;j<16;j++)input[j]=.5+(rows[i].a[j]-m.mean[j])/m.scale[j];
   CUDA_CHECK(cudaMemcpy(x,input,sizeof(input),cudaMemcpyHostToDevice));
   replicate_sample<<<7,256>>>(x);ei_frame=i-start;
   net.continuous(i-lo,x,y,p,nullptr);
  }
  ei_variance<<<(cells+255)/256,256>>>(freq.get(),var.get());
  sums.download(h.data(),h.size());var.download(vi.data(),vi.size());
  double v[5]={};for(auto n:vi)v[0]+=double(n)/ei_frames;
  // Subtract each group's mean separately per tick phase and discharge.
  for(int t=0;t<T;t++){
   double avg[552]{};
   for(int f=0;f<ei_frames;f++)for(int w=0;w<552;w++)
    avg[w]+=double(h[(f*T+t)*552+w])/ei_frames;
   for(int f=0;f<ei_frames;f++){
    double total=0;
    for(int b=0;b<46;b++){
     double block=0;
     for(int w=b*12;w<b*12+12;w++){
      double z=h[(f*T+t)*552+w];v[4]+=z;
      double d=z-avg[w];v[1]+=d*d;block+=d;
     }
     v[2]+=block*block;total+=block;
    }
    v[3]+=total*total;
   }
  }
  for(int j=0;j<5;j++)all[j]+=v[j];
  printf("shot %d %.0f %.0f %.0f %.0f %.0f\n",rows[lo].id,v[0],v[1],v[2],v[3],v[4]);
 }
 double den=all[0];
 printf("sync rate %.7f within %.10g block %.10g far %.10g population %.6f\n",
  all[4]/(6.*ei_frames*T*shape::neurons),(all[1]-den)/(1919.*den),
  (all[2]-all[1])/(11.*1920*den),(all[3]-all[2])/(45.*12*1920*den),all[3]/den);
 return 0;
}
