// Joint encoder, recurrent native SNN and channel-specific spike decoder.
constexpr int channels=62, width_io=512, nh_io=16, enc_count=channels*D*4;
#ifdef SHD_WINDOW_HEAD
constexpr int outputs_io=K;
#else
constexpr int outputs_io=1;
#endif
constexpr int row_io=nh_io*(width_io+1)+outputs_io*(nh_io+1), io_size=enc_count+channels*row_io;
__device__ constexpr int output_io(int k){return nh_io*(width_io+1)+(k%outputs_io)*nh_io;}
__device__ constexpr int bias_io(int k){return row_io-outputs_io+k%outputs_io;}
static_assert(T==32 && K==12);
__device__ constexpr int cue_index(int r,int t){
#ifdef SHD_MAST
 return 4*((r%D)%4)+t/2;
#elif defined(SHD_RECALL)
 return 4*((r%D)%3)+t/2;
#else
 return t/2;
#endif
}
__device__ constexpr int read_window(int k){
#ifdef SHD_RECALL
 return K-1;
#else
 return k;
#endif
}
template<bool back>
__global__ void inject_io(const float*x,half*ext,const float*gain,const float*p,
                         const float*adj,float*dg,float*g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=R*T)return;
 int t=i/R,r=i%R,j=r*4+t/2,b=r%bands;
 float z=0;
 if(r<channels*D&&t<8&&!(t%2)){
  float a=2.5f*x[r/D*(D+K)+cue_index(r,t)];
  z=a*p[j]*gain[b];
  if constexpr(back){
   float d=adj[i]/loss_scale;
   g[j]+=d*a*gain[b];
   atomicAdd(dg+b,d*a*p[j]);
  }
 }
 if constexpr(!back)ext[i]=__float2half(z);
}
#ifdef SHD_FLOW
__global__ void only_first(float*e,const unsigned short*r,int){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<shape::neurons&&r[i]>=D)for(int t=0;t<T;t++)e[t*shape::neurons+i]=0;
}
#endif
template<bool back,bool compressed=false>
__global__ void cell_head(const half*tape,const shape::Region*roi,full_shd::Thresholds cut,
 const float*x,float*y,const float*params,float*grads,float*err,
 const unsigned*bits=nullptr,const unsigned*map=nullptr){
 int s=blockIdx.x/K,k=blockIdx.x%K,h=threadIdx.x/32,l=threadIdx.x%32,i=threadIdx.x;
 __shared__ float f[width_io],z[nh_io],v[nh_io],dz[nh_io],dy;
 int off=0;
 if constexpr(compressed){
#ifdef SHD_ROI_BITS
  unsigned j=s*D+h,b=l;
  constexpr int pitch=R;
#else
  unsigned m=map[s*512+i],j=m>>5,b=m&31;
  constexpr int pitch=shape::warps*64;
#endif
  auto q=bits+2*read_window(k)*pitch+j;
  f[i]=float(((*q>>b)&1)+((q[pitch]>>b)&1));
#ifdef SHD_CONTEXT
  q=bits+j;
  f[i]+=(l&1?.5f:-.5f)*float(((*q>>b)&1)+((q[pitch]>>b)&1));
#endif
 }else{
 auto q=roi[s*D+h];
 int j=(2*l+1)*q.cells/64,nt=q.tiles*shape::tile_cells;
 int c=q.warp*shape::cells_per_warp+(j<nt?(q.first_tile%shape::tiles_per_warp)*shape::tile_cells+j:
 shape::tensor_cells+(q.first_pair%shape::pairs_per_warp)*shape::pair_cells+j-nt);
#ifdef SHD_PORTS
 c=q.portal_cell+l;
#endif
 off=(8+2*read_window(k))*shape::neurons+c;
 float u=full_shd::threshold_float(cut,full_shd::threshold_module(c));
 f[i]=float(__half2float(tape[off])>=u)+float(__half2float(tape[off+shape::neurons])>=u);
#ifdef SHD_CONTEXT
 int first=off-2*k*shape::neurons;
 f[i]+=(l&1?.5f:-.5f)*(float(__half2float(tape[first])>=u)+float(__half2float(tape[first+shape::neurons])>=u));
#endif
#ifdef SHD_PORTS
 if(l>=30)f[i]=0;
#endif
 }
 __syncthreads();
 const float*p=params+enc_count+s*row_io;
 float*g=grads+enc_count+s*row_io;
 constexpr int b=width_io*nh_io;
 float a=0;
 for(int j=l;j<width_io;j+=32)a+=f[j]*p[h*width_io+j];
 a=sumlane<32>(a)+p[b+h];
 if(!l){z[h]=a;v[h]=activation(a);}
 __syncthreads();
 if(!i){
  float score=p[bias_io(k)];
  for(int j=0;j<nh_io;j++)score+=v[j]*p[output_io(k)+j];
  y[s*K+k]=.5f+score/3;
  if constexpr(back){
   dy=(score-3*(x[s*(D+K)+D+k]-.5f))/(channels*K);
   atomicAdd(g+bias_io(k),dy);
   for(int j=0;j<nh_io;j++){
    dz[j]=dy*p[output_io(k)+j]*actgrad(z[j]);
    atomicAdd(g+b+j,dz[j]);atomicAdd(g+output_io(k)+j,dy*v[j]);
   }
  }
 }
 if constexpr(back){
  __syncthreads();
  float d=0;
  for(int j=0;j<nh_io;j++){
   d+=dz[j]*p[j*width_io+i];
   if(f[i])atomicAdd(g+j*width_io+i,dz[j]*f[i]);
  }
#ifdef SHD_PORTS
  if(l>=30)return;
#endif
#ifdef SHD_CONTEXT
  if constexpr(!compressed)for(int j=off;j<=off+shape::neurons;j+=shape::neurons){
   atomicAdd(err+j,d);
   atomicAdd(err+j-2*k*shape::neurons,d*(l&1?.5f:-.5f));
  }
#else
#ifdef SHD_RECALL
  if constexpr(!compressed)if(err){atomicAdd(err+off,d);atomicAdd(err+off+shape::neurons,d);}
#else
  if constexpr(!compressed)if(err){err[off]=d;err[off+shape::neurons]=d;}
#endif
#endif
 }
}
void ChaosNative::joint(int i,const float*x,float*y,float*p,float*g,bool train){
 x+=i*channels*(D+K);y+=i*channels*K;
 auto gain=a.weights_.get()+a.input_offset();
 inject_io<false><<<grid(T*R),threads>>>(x,a.external_.get(),gain,p,nullptr,nullptr,nullptr);
 CUDA_CHECK(full_shd::native_forward(a.native_weights(),a.plan_.get(),a.boxes_.get(),a.final_v_.get(),
   a.final_spikes_.get(),T,a.external_.get(),a.tape_.get(),nullptr,a.thresholds(),a.leaks(),
   a.dynamics(),a.dynamics_tape(),a.transport()));
 if(train){
  a.regional_error_.resize(size_t(T)*shape::neurons);
  a.regional_error_.zero();
  cell_head<true><<<channels*K,width_io>>>(a.tape_.get(),a.regions_.get(),a.thresholds(),x,y,p,g,a.regional_error_.get());
  a.backward_adaptive({a.tiles_.get(),a.pairs_.get(),a.roi_.get(),a.targets_.get()},T);
  inject_io<true><<<grid(T*R),threads>>>(x,nullptr,gain,p,a.current_adjoint_.get(),a.gradient_.get()+a.input_offset(),g);
#ifdef SHD_FLOW
  static bool probe=true;
  if(probe&&std::getenv("CHECK_FLOW")){
   probe=false;
   auto graph=shape::make_graph();int tag=task*100+chaos::load;
   only_first<<<grid(shape::neurons),threads>>>(a.regional_error_.get(),a.roi_.get(),0);
   a.backward_adaptive({a.tiles_.get(),a.pairs_.get(),a.roi_.get(),a.targets_.get()},T,0,{},false);
   std::vector<int> distance(R,999);
   for(int r=0;r<D;r++)distance[r]=0;
   for(int d=0;d<2;d++)for(int r=0;r<R;r++)if(distance[r]==d)
    for(int j=graph.roi_offsets[r];j<graph.roi_offsets[r+1];j++){
     int s=graph.roi_sources[j];distance[s]=std::min(distance[s],d+1);
    }
   std::vector<double> byroi(R);std::vector<half> tmp(shape::neurons);
   for(int t=0;t<T;t++){
    CUDA_CHECK(cudaMemcpy(tmp.data(),a.delta_.get()+t*shape::neurons,shape::neurons*2,cudaMemcpyDeviceToHost));
    for(int i=0;i<shape::neurons;i++)byroi[graph.neuron_roi[i]]+=fabs(__half2float(tmp[i]));
   }
   for(int d=0;d<4;d++){
    int n=0,nz=0;double total=0;
    for(int r=0;r<R;r++)if(std::min(distance[r],3)==d){n++;nz+=byroi[r]>0;total+=byroi[r];}
    printf("hops,%d,%d,%d,%d,%.9g\n",tag,d,n,nz,total);
   }
  }
#endif
 }
#if defined(SHD_FLOW) && defined(SHD_SPIKE_IO) && !defined(SHD_CONTEXT)
 else if(g&&std::getenv("FIT_TAPE"))cell_head<true><<<channels*K,width_io>>>(a.tape_.get(),a.regions_.get(),a.thresholds(),x,y,p,g,nullptr);
#endif
 else cell_head<false><<<channels*K,width_io>>>(a.tape_.get(),a.regions_.get(),a.thresholds(),x,y,p,g,nullptr);
}
int joint_run(int argc,char**argv){
 std::setvbuf(stdout,nullptr,_IOLBF,0);
 for(int arg=1;arg<argc;arg++){
  int code=std::stoi(argv[arg]);task=code/100;chaos::load=code%100;
#ifdef SHD_RECALL
  if(code!=304&&code!=312)return 2;
#else
  if(code!=104&&code!=116&&code!=204&&code!=216)return 2;
#endif
  std::string name="out/joint"+std::to_string(code);
  ChaosNative net(false);Ring data(channels);
  auto orig=net.state();std::vector<float> start(io_size),saved,trained;
  std::mt19937 rng(1);std::normal_distribution<float> noise;
  for(int i=0;i<enc_count;i++)start[i]=1+.25f*noise(rng);
  for(int c=0;c<channels;c++){
   auto w=start.data()+enc_count+c*row_io;
   for(int i=0;i<width_io*nh_io;i++)w[i]=.055f*noise(rng);
   for(int i=0;i<nh_io;i++)w[(width_io+1)*nh_io+i]=.25f*noise(rng);
   for(int k=1;k<outputs_io;k++)std::copy_n(w+(width_io+1)*nh_io,nh_io,w+(width_io+1+k)*nh_io);
  }
  Device<float> p(io_size),g(io_size),m(io_size),v(io_size),x(Ntrain*channels*(D+K)),y(Ntest*channels*K);
  p.upload(start.data(),io_size);g.zero();m.zero();v.zero();
  double best=1e20;int epoch=0;
  for(int e=0;e<=Epochs+1;e++){
   bool test=e>Epochs;
   if(test){net.restore(trained);p.upload(saved.data(),io_size);}
   if(e&&!test){
    auto X=data.data(e,Ntrain);x.upload(X.data(),X.size());
    for(int i=0;i<Ntrain;i++){
     net.joint(i,x.get(),y.get(),p.get(),g.get(),true);
     if((i+1)%Batch==0){
      int b=((e-1)*Ntrain+i+1)/Batch;
      float r=e>12?.35f:1;
      optimize<<<grid(io_size),threads>>>(p.get(),g.get(),m.get(),v.get(),io_size,.003f*r,
       1/(1-std::pow(.9f,b)),1/(1-std::pow(.999f,b)));
      net.step(.0003f*r);
     }
    }
   }
   int count=test?Ntest:Nval;
   auto X=data.data(test?201:101,count);x.upload(X.data(),X.size());
   cudaEvent_t a,b;CUDA_CHECK(cudaEventCreate(&a));CUDA_CHECK(cudaEventCreate(&b));
   CUDA_CHECK(cudaEventRecord(a));
   for(int i=0;i<count;i++)net.joint(i,x.get(),y.get(),p.get(),g.get(),false);
   CUDA_CHECK(cudaEventRecord(b));
   std::vector<float> out(count*channels*K);y.download(out.data(),out.size());
   float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);
   auto q=quality(X,out);
   std::printf("%d %s %d r2 %.5f exact %.5f F1 %.5f us %.2f\n",code,test?"test":"val",test?epoch:e,q.r2[0],q.exact,q.f1,ms*1000/count);
   if(!test&&e&&q.score()<best){
    best=q.score();saved.resize(io_size);p.download(saved.data(),io_size);trained=net.state();epoch=e;
   }
  }
  int b=parameters,l=b+2*full_shd::threshold_modules;
  int edge=l+region_parameters+bands+quant_parameters;
  std::printf("changed input %zu local %zu threshold %zu leak %zu route %zu output %zu\n",
   changes(start.data(),saved.data(),enc_count),changes(orig.data(),trained.data(),b),
   changes(orig.data()+b,trained.data()+b,full_shd::threshold_modules),
   changes(orig.data()+l-full_shd::threshold_modules,trained.data()+l-full_shd::threshold_modules,full_shd::threshold_modules),
   changes(orig.data()+edge,trained.data()+edge,trained.size()-edge),
   changes(start.data()+enc_count,saved.data()+enc_count,io_size-enc_count));
  std::ofstream F(name+".bin",std::ios::binary);
  F.write((char*)saved.data(),saved.size()*4);F.write((char*)trained.data(),trained.size()*4);F.close();
  if(!F)throw std::runtime_error("save");
 }
 return 0;
}
