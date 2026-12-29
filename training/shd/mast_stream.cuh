#ifdef SHD_DELIVERY
static bool delivery_training=false;
#endif
#ifdef SHD_PAIR
#include "mast_pair.cuh"
#else
// A step consumes one 4 kHz sample. Only the recurrent state crosses a sample boundary.
void ChaosNative::continuous(int i,const float*x,float*y,float*p,float*g){
 bool teach=g!=nullptr;
 a.resumed_voltage_.resize(shape::neurons);a.resumed_spikes_.resize(shape::neurons);
 a.stream_activity_.resize(R);a.initial_activity_.resize(R);
 a.relay_carry_.resize(full_shd::native_forward_relay_words());
 auto v=a.final_v_.get(),pv=a.resumed_voltage_.get();
 auto s=a.final_spikes_.get(),ps=a.resumed_spikes_.get();
 if(i&1){std::swap(v,pv);std::swap(s,ps);}
 if(i&&teach)CUDA_CHECK(cudaMemcpyAsync(a.initial_activity_.get(),a.stream_activity_.get(),R*sizeof(half),cudaMemcpyDeviceToDevice));
 static const bool no_trace=std::getenv("NO_TRACE")!=nullptr;
 full_shd::ForwardCarry carry{i?pv:nullptr,i?ps:nullptr,a.stream_activity_.get(),a.relay_carry_.get()};
 auto gain=a.weights_.get()+a.input_offset();
 inject_io<false><<<grid(T*R),threads>>>(x,a.external_.get(),gain,p,nullptr,nullptr,nullptr);
 CUDA_CHECK(full_shd::native_forward(a.native_weights(),a.plan_.get(),a.boxes_.get(),v,s,T,a.external_.get(),a.tape_.get(),
  nullptr,a.thresholds(),a.leaks(),a.dynamics(),teach?a.dynamics_tape():full_shd::DynamicsTape{},no_trace?full_shd::FullTransport{}:a.transport(i*T),carry));
 if(!teach){
  cell_head<false><<<channels*K,512>>>(a.tape_.get(),a.regions_.get(),a.thresholds(),x,y,p,nullptr,nullptr);
  return;
 }
 a.regional_error_.resize(size_t(T)*shape::neurons);a.regional_error_.zero();
 cell_head<true><<<channels*K,512>>>(a.tape_.get(),a.regions_.get(),a.thresholds(),x,y,p,g,a.regional_error_.get());
 full_shd::DetachedBoundary init{carry.previous_voltage,carry.previous_spikes,i?a.initial_activity_.get():nullptr};
 a.backward_adaptive({a.tiles_.get(),a.pairs_.get(),a.roi_.get(),a.targets_.get()},T,i*T,init);
 inject_io<true><<<grid(T*R),threads>>>(x,nullptr,gain,p,a.current_adjoint_.get(),a.gradient_.get()+a.input_offset(),g);
}
#endif
template<bool Back>__global__ void small_frame(int id,int t,const float*x,Net*p,Net*g,float*f,float*df,float*mem){
 int l=threadIdx.x;
 if(id==3){
  float before=t?mem[(1-(t&1))*D+l]:0;
  gru<Back>(p->c,&g->c,x,l,f,df,before);
  if(!Back)mem[(t&1)*D+l]=f[(K-1)*D+l];
 }else{
  if(!Back){
   for(int j=0;j<D-1;j++)mem[j*D+l]=t?mem[(j+1)*D+l]:.5f;
   mem[(D-1)*D+l]=x[l];
  }
  attention<Back>(p->c,&g->c,mem,l,f+(K-1)*D,df+(K-1)*D,true);
 }
}
__global__ void replicate_sample(float*x){
 int i=threadIdx.x+blockIdx.x*blockDim.x;
 if(i<28*(channels-1))x[i+28]=x[i%28];
}
int mast_stream(){
#ifdef SHD_WHOLE
 constexpr int io_size=enc_count+4*global_n+4;
#endif
 std::setvbuf(stdout,nullptr,_IOLBF,0);
 auto &m=mast();
 const bool replay=std::getenv("REPLAY_STREAM"),reset=std::getenv("RESET_EACH");
 if(!replay&&(reset||std::getenv("NO_TRACE")))return 2;
 for(int id:{3,4,0}){
  if(id&&(replay||std::getenv("ONLY_SNN")))continue;
  Runner r(1,id);const char*name=names[id];
#ifdef SHD_CRITICAL
  Device<float> prior(2*mods+998);
  int setting=getenv("SETTING")?atoi(getenv("SETTING")):0;
#endif
  if(!id)CUDA_CHECK(full_shd::configure_native_forward(full_shd::ThresholdMode::PerModule,full_shd::LeakMode::PerModule,true,true));
  Device<float> mem(D*D),x(channels*28),y(channels*K),ans(4),p(io_size),g(io_size),mom(io_size),var(io_size);
#ifdef SHD_WHOLE
  y.resize(4+4*global_blocks);
#endif
  if(!id){
   std::vector<float> io(io_size);
   std::mt19937 rng(1);std::normal_distribution<float> noise;
   for(int i=0;i<enc_count;i++)io[i]=1+.25f*noise(rng);
#ifdef SHD_WHOLE
   for(int i=0;i<4*global_n;i++)io[enc_count+i]=.25f*noise(rng);
#else
   for(int c=0;c<channels;c++){
    auto w=io.data()+enc_count+c*row_io;
    for(int i=0;i<width_io*nh_io;i++)w[i]=.055f*noise(rng);
    for(int i=0;i<nh_io;i++)w[(width_io+1)*nh_io+i]=.25f*noise(rng);
    for(int k=1;k<outputs_io;k++)std::copy_n(w+(width_io+1)*nh_io,nh_io,w+(width_io+1+k)*nh_io);
   }
#endif
   if(replay
#if defined(SHD_PROBE) || defined(SHD_CRITICAL) || (defined(SHD_DELIVERY) && !defined(SHD_RESTART))
    ||true
#endif
   ){
    auto weights=r.native->state();
    std::ifstream file("SNN.stream.bin",std::ios::binary);
    file.read((char*)io.data(),io.size()*4);file.read((char*)weights.data(),weights.size()*4);
    if(!file)throw std::runtime_error("stream checkpoint");
#ifdef SHD_CRITICAL
    tune_critical(weights,setting);
    prior.upload(weights.data()+parameters,2*mods+998);
#endif
    r.native->restore(weights);
#ifdef SHD_ABLATE
    r.native->ablate(std::atoi(std::getenv("CUT")));
#endif
   }
   p.upload(io.data(),io_size);g.zero();mom.zero();var.zero();
#ifdef SHD_EI
   if(getenv("EI_SYNC"))return ei_run(*r.native,x.get(),y.get(),p.get());
#endif
#ifdef SHD_CRITICAL
   if(getenv("MEASURE"))return critical_run(*r.native,x.get(),y.get(),p.get());
#endif
#ifdef SHD_PROBE
   return probe_run(*r.native,x.get(),y.get(),p.get(),g.get());
#endif
  }
  float*buf;CUDA_CHECK(cudaMallocHost(&buf,32*sizeof(float)));
#ifdef SHD_DELIVERY
  std::ofstream predictions("raw.bin",std::ios::binary);
#endif
  for(int part:{0,1,2}){
   if(replay&&part!=2)continue;
   auto& rows=m.rows[part];int tick=0,seen=0,miss=0;
   std::vector<double> us;double se=0,ae=0,hold=0;
#ifdef SHD_DELIVERY
   auto started=std::chrono::steady_clock::now();
   delivery_training=part==0;
#endif
#ifdef SHD_PAIR
   int starts=0,active=0;double gated=0,raw=0,ha=0;
#endif
   for(int i=0;i<int(rows.size());i++){
    auto &row=rows[i];if(reset||!i||rows[i-1].id!=row.id)tick=0;
#ifdef SHD_PAIR
    bool train=prefix;
    bool changed=false;
    if(tick)for(int k=20;k<24;k++)changed|=row.a[k]!=rows[i-1].a[k];
    prefix=!part&&!train&&changed&&i+1<int(rows.size())&&rows[i+1].id==row.id&&++starts%7==0;
    bool eligible=tick>=2&&!changed;
#else
    bool train=part==0&&(i+1)*4096/rows.size()!=i*4096/rows.size();
#endif
    auto begin=std::chrono::steady_clock::now();
    for(int j=0;j<16;j++)buf[j]=.5+(row.a[j]-m.mean[j])/m.scale[j];
#ifdef SHD_PAIR
    if(train)for(int j=16;j<28;j++){int k=16+j%4;buf[j]=.5+(row.a[k]-row.a[k+4])/120.;}
#else
    if(train)for(int j=16;j<28;j++){int k=16+j%4;buf[j]=.5+(row.a[k]-m.mean[k])/m.scale[k];}
#endif
    CUDA_CHECK(cudaMemcpyAsync(x.get(),buf,(train?28:16)*4,cudaMemcpyHostToDevice));
    if(!id){
     replicate_sample<<<7,256>>>(x.get());
#ifdef SHD_ABLATE
     r.native->continuous(getenv("CLEAR_STATE")?0:tick,x.get(),y.get(),p.get(),train?g.get():nullptr);
#else
     r.native->continuous(tick,x.get(),y.get(),p.get(),train?g.get():nullptr);
#endif
    }else{
     small_frame<false><<<1,D>>>(id,tick,x.get(),r.p.get(),r.grad.get(),r.f.get(),r.df.get(),mem.get());
     if(train){
      r.df.zero();forecast<true><<<1,H>>>(1,r.p.get(),r.f.get(),x.get(),nullptr,r.grad.get(),r.df.get());
      small_frame<true><<<1,D>>>(id,tick,x.get(),r.p.get(),r.grad.get(),r.f.get(),r.df.get(),mem.get());
     }else forecast<false><<<1,H>>>(1,r.p.get(),r.f.get(),x.get(),y.get(),nullptr,nullptr);
    }
    tick++;
    if(train&&++seen%Batch==0){
#ifdef SHD_PAIR
     if(seen%1024==0)printf("pairs %d\n",seen);
#endif
     int step=seen/Batch;float lr=step>384?.00105f:.003f,aa=1/(1-std::pow(.9f,step)),bb=1/(1-std::pow(.999f,step));
     if(!id){
      optimize<<<grid(io_size),threads>>>(p.get(),g.get(),mom.get(),var.get(),io_size,lr,aa,bb);
      r.native->step(lr*.1f);
#ifdef SHD_CRITICAL
      if(setting)critical_prior<<<grid(2*mods+998),threads>>>(r.native->critical_weights(),prior.get());
#endif
     }else{
      constexpr int count=sizeof(Net)/4;
      optimize<<<grid(count),threads>>>((float*)r.p.get(),(float*)r.grad.get(),(float*)r.m.get(),(float*)r.v.get(),count,lr,aa,bb);
     }
    }
    if(part){
#ifdef SHD_WHOLE
     CUDA_CHECK(cudaMemcpyAsync(buf+28,y.get(),16,cudaMemcpyDeviceToHost));
#else
     mast_vote<<<1,32>>>(y.get(),ans.get(),id?1:channels);
     CUDA_CHECK(cudaMemcpyAsync(buf+28,ans.get(),16,cudaMemcpyDeviceToHost));
#endif
    }
    CUDA_CHECK(cudaStreamSynchronize(0));
    if(part){
#ifdef SHD_PAIR
     active+=eligible;
     for(int j=0;j<4;j++){
      double d=row.a[16+j]-row.a[20+j],pred=120.*(buf[28+j]-.5);
      if(!std::isfinite(pred))throw std::runtime_error("nonfinite");
      raw+=fabs(pred-d);gated+=eligible?fabs(pred-d):fabs(d);ha+=eligible?fabs(d):0;
      buf[j]=row.a[20+j]+(eligible?pred:0);
     }
#else
     for(int j=0;j<4;j++)buf[j]=m.mean[16+j]+m.scale[16+j]*(buf[28+j]-.5);
#endif
     double dt=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
     us.push_back(dt);miss+=dt>100;
#ifdef SHD_DELIVERY
     if(part==2)predictions.write((char*)(buf+28),16);
#endif
     for(int j=0;j<4;j++){
      double d=buf[j]-row.a[j+16];if(!std::isfinite(d))throw std::runtime_error("nonfinite prediction");
      se+=d*d;ae+=fabs(d);hold+=fabs(row.a[j+20]-row.a[j+16]);
     }
    }
   }
#ifdef SHD_DELIVERY
   if(!part)printf("training_seconds %.4f\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
#endif
   if(!part){
    printf("trained %s %d\n",name,seen);r.capture();
#ifdef SHD_MAST_TOPOLOGY
    r.native->route_stats();
#endif
    std::ofstream out(std::string(name)+".stream.bin",std::ios::binary);
    if(!id){std::vector<float> io(io_size);p.download(io.data(),io_size);out.write((char*)io.data(),io_size*4);out.write((char*)r.trained.data(),r.trained.size()*4);}
    else out.write((char*)&r.best,sizeof(Net));
   }else{
    std::sort(us.begin(),us.end());size_t n=us.size();
#ifdef SHD_PAIR
    printf("active %d hold %.6f raw_all %.6f gated %.6f\n",active,ha/(4*active),raw/(4*n),gated/(4*n));
#endif
    printf("miss250 %zu\n",size_t(us.end()-std::upper_bound(us.begin(),us.end(),250.)));
    printf("%s part%d n%zu mae %.4f rmse %.4f hold %.4f p50 %.2f p95 %.2f p99 %.2f max %.2f late %d\n",name,part,n,ae/(4*n),sqrt(se/(4*n)),hold/(4*n),us[n/2],us[n*95/100],us[n*99/100],us.back(),miss);
   }
  }
  CUDA_CHECK(cudaFreeHost(buf));
 }
 return 0;
}
