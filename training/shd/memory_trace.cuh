// Frozen checkpoint. Fit per-channel nearest centroids separately at each lag.
// Raw features come from the training forward tape. Use the same examples in all arms.
constexpr int NS=32;
__global__ void sample_trace(const half*tape,const shape::Region*roi,full_shd::Thresholds th,float*dst,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*D*K*NS)return;
 int j=i%NS,r=((i/NS/D)/K)*D+(i/NS)%D,k=(i/NS/D)%K;
 auto g=roi[r];
 int nt=g.tiles*shape::tile_cells;
 int a=(2*j+1)*g.cells/(2*NS);
 int c=g.warp*shape::cells_per_warp+(a<nt?(g.first_tile%shape::tiles_per_warp)*shape::tile_cells+a:
 shape::tensor_cells+(g.first_pair%shape::pairs_per_warp)*shape::pair_cells+a-nt);
 float cut=full_shd::threshold_float(th,full_shd::threshold_module(c));
 float u=__half2float(tape[(2*k+8)*shape::neurons+c]),v=__half2float(tape[(2*k+9)*shape::neurons+c]);
 dst[i]=cut>=32000?0:v;
 dst[n*D*K*NS+i]=float(u>=cut)+float(v>=cut);
}
struct ReadProbe{
 int n,m,w;
 std::vector<float> centers;
 std::vector<int> count;
 double correct[K]={},sq[K]={},sum[K]={},ss[K]={},activity[K]={},pos=0,tp=0,exact=0;
 ReadProbe(int num,int width):n(num),m(chaos::load),w(width),centers(n*K*m*w),count(n*m){}
 void step(const float*input,const float*obs,bool fit,const float*targets){
  for(int s=0;s<n;s++){
   auto x=input+s*(D+K);
   int code=0;
   for(int j=0;j<4;j++)code|=int(x[j]>.5f)<<j;
   int label=m==4?code/5:code;
   if(fit)count[s*m+label]++;
   bool ok=true;
   for(int k=0;k<K;k++){
    auto f=obs+(s*K+k)*w;
    auto base=centers.data()+((s*K+k)*m)*w;
    if(fit){
     for(int j=0;j<w;j++)base[label*w+j]+=f[j];
     continue;
    }
    float low=1.e30f;int pred=0;
    int bestk=k;
#ifdef SHD_BLIND
    for(int t=0;t<K;t++){
     base=centers.data()+((s*K+t)*m)*w;
#else
    { int t=k;
#endif
    for(int l=0;l<m;l++){
     float e=0;
     for(int j=0;j<w;j++){float d=f[j]-base[l*w+j];e+=d*d;}
     if(e<low){pred=l;low=e;bestk=t;}
    }
    }
    for(int j=0;j<w;j++)activity[k]+=f[j]/w;
    correct[k]+=pred==label;
    double a=x[D+k],b=targets[pred*K+bestk];
    sq[k]+=(a-b)*(a-b);ss[k]+=a*a;sum[k]+=a;
    if(task==2){pos+=a+b;tp+=a*b;ok&=a==b;}
   }
   if(!fit&&ok)exact++;
  }
 }
 void normalize(){
  for(int i=0;i<n*K*m;i++){
   int z=count[(i/m/K)*m+i%m];if(!z)throw std::runtime_error("empty class");
   for(int j=0;j<w;j++)centers[i*w+j]/=z;
  }
 }
 void report(std::ofstream&o,const char*stage){
  double N=Ntest*n,S=0,U=0,Q=0;
  for(int k=0;k<K;k++){
   S+=sum[k];U+=ss[k];Q+=sq[k];
   o<<stage<<","<<2*(k+1)<<","<<correct[k]/N<<","<<activity[k]/N<<","<<sq[k]/N<<"\n";
  }
  std::printf("%s first %.3f last %.3f r2 %.3f F1 %.3f exact %.3f\n",stage,correct[0]/N,correct[K-1]/N,1-Q/(U-S*S/(N*K)),pos?2*tp/pos:0,task==2?exact/N:0);
 }
};
void trace_memory(Runner&r,Ring&ring,const std::string&file){
 const int n=ring.n,d=n*D*K;
 const bool raw=r.native!=nullptr;
 ReadProbe pooled(n,D),tape(n,D),sp(n,raw?D*NS:1),vol(n,raw?D*NS:1);
 std::vector<float> f(d),v(2*d*NS),targets(chaos::load*K);
 Device<float> gpu(v.size());
 if(raw)r.native->prep();
 std::printf("%s\n",file.c_str());
 for(int pass=0;pass<2;pass++){
  auto x=ring.data(pass?201:1,Ntest);
  r.x.upload(x.data(),x.size());
  for(int i=0;i<Ntest;i++){
   int off=i*n*(D+K);
   auto in=x.data()+off;
   if(!pass)for(int s=0;s<n;s++){
    auto a=in+s*(D+K);int z=0;
    for(int j=0;j<4;j++)z|=int(a[j]>.5f)<<j;
    std::copy_n(a+D,K,targets.data()+(chaos::load==4?z/5:z)*K);
   }
   if(raw)r.native->encode(n,r.x.get()+off,r.f.get(),false);
   else r.smaller<false>(r.x.get()+off);
   r.f.download(f.data(),d);
   pooled.step(in,f.data(),!pass,targets.data());
   if(raw){
    auto&a=*r.native;
    r.native->encode(n,r.x.get()+off,r.f.get(),true);
    sample_trace<<<grid(d*NS),threads>>>(a.tape_ptr(),a.regions_ptr(),a.cutoffs(),gpu.get(),n);
    gpu.download(v.data(),v.size());r.f.download(f.data(),d);
    tape.step(in,f.data(),!pass,targets.data());
    sp.step(in,v.data()+d*NS,!pass,targets.data());
    vol.step(in,v.data(),!pass,targets.data());
   }
  }
  if(!pass){pooled.normalize();if(raw){tape.normalize();sp.normalize();vol.normalize();}}
 }
 std::ofstream o(file+
#ifdef SHD_BLIND
    ".free"
#else
    ".trace"
#endif
    );
 o<<"stage,silent_ticks,accuracy,mean,mse\n";
 pooled.report(o,raw?"inference":"gru");
 if(raw){tape.report(o,"pooled");sp.report(o,"spikes");vol.report(o,"voltage");}
}



