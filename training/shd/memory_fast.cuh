#ifdef SHD_ROI_BITS
constexpr int pitch_io=R;
#else
constexpr int pitch_io=shape::warps*64;
#endif
static_assert(shape::cells_per_warp==1920);
__device__ float fired_io(const uint32_t*bits,unsigned index,int k){
 int j=index>>5,shift=index&31;
 auto p=bits+2*read_window(k)*pitch_io+j;
 float v=float(((*p>>shift)&1)+((p[pitch_io]>>shift)&1));
#ifdef SHD_CONTEXT
 p=bits+j;
#ifdef SHD_ROI_BITS
 int lane=shift;
#else
 int lane=j%32;
#endif
 v+=(lane&1?.5f:-.5f)*float(((*p>>shift)&1)+((p[pitch_io]>>shift)&1));
#endif
 return v;
}
__global__ void scalar_io(const uint32_t*bits,const uint32_t*map,const float*p,float*y){
 int s=blockIdx.x/K,k=blockIdx.x%K,i=threadIdx.x,h=i/32,l=i%32;
 __shared__ float x[512],o[16];
 x[i]=fired_io(bits,map[s*512+i],k);
 __syncthreads();
 p+=enc_count+s*row_io;
 float a=0;
 #pragma unroll
 for(int j=l;j<512;j+=32)a+=x[j]*p[h*512+j];
 a=sumlane<32>(a)+p[8192+h];
 if(!l)o[h]=activation(a)*p[output_io(k)+h];
 __syncthreads();
 if(!h){float r=sumlane<32>(l<16?o[l]:0.f);if(!l)y[s*K+k]=.5f+(r+p[bias_io(k)])/3;}
}
template<int W>
__global__ void tensor_io(const uint32_t*bits,const uint32_t*map,const float*p,const half*hp,float*y){
 using namespace nvcuda;
 int s=blockIdx.x,i=threadIdx.x,w=i/32,l=i%32;
#ifdef SHD_EPISODES
 bits+=blockIdx.y*(2*K*pitch_io);
 y+=blockIdx.y*channels*K;
#endif
 __shared__ __align__(32) half x[16][512];
 __shared__ __align__(32) float part[W][256];
 for(int j=i;j<512;j+=W*32){
#ifdef SHD_ROI_BITS
  unsigned m=s*512+j;
#else
  unsigned m=map[s*512+j];
#endif
  #pragma unroll
  for(int k=0;k<16;k++)x[k][j]=__float2half(k<K?fired_io(bits,m,k):0.f);
 }
 __syncthreads();
 wmma::fragment<wmma::accumulator,16,16,16,float> c;
 wmma::fill_fragment(c,0.f);
 #pragma unroll
 for(int j=w*16;j<512;j+=W*16){
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
  wmma::load_matrix_sync(a,&x[0][j],512);
  wmma::load_matrix_sync(b,hp+s*8192+j,512);
  wmma::mma_sync(c,a,b,c);
 }
 wmma::store_matrix_sync(part[w],c,16,wmma::mem_row_major);
 __syncthreads();
 p+=enc_count+s*row_io;
 for(int j=i;j<256;j+=W*32){
  int h=j%16;
  float a=p[8192+h];
  #pragma unroll
  for(int q=0;q<W;q++)a+=part[q][j];
  float r=sumlane<16>(activation(a)*p[output_io(j/16)+h]);
  if(!h&&j/16<K)y[s*K+j/16]=.5f+(r+p[bias_io(j/16)])/3;
 }
}
void ChaosNative::fast_io(int i,const float*x,float*y,float*p,uint32_t*bits,const uint32_t*map,const half*hp,int mode){
 if(mode==99){a.external_.zero();return;}
 x+=i*channels*(D+K);y+=i*channels*K;
 if(mode>=0){
  inject_io<false><<<grid(8*R),threads>>>(x,a.external_.get(),a.weights_.get()+a.input_offset(),p,nullptr,nullptr,nullptr);
  CUDA_CHECK(full_shd::native_inference(a.native_weights(),a.plan_.get(),a.boxes_.get(),T,a.external_.get(),
    bits,a.threshold_access_,a.inference_thresholds_.get(),a.leak_access_,a.inference_leaks_.get(),nullptr,true));
 }
 if(mode==0)return;
 mode=std::abs(mode);
 if(mode==1)scalar_io<<<channels*K,512>>>(bits,map,p,y);
 if(mode==2)tensor_io<8><<<channels,256>>>(bits,map,p,hp,y);
 if(mode==3)tensor_io<16><<<channels,512>>>(bits,map,p,hp,y);
}
#ifdef SHD_EPISODES
__global__ void reorder_io(const float*w,half2*dst){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=shape::parameters/2)return;
 w+=(id/3072)*6144;
 int j=id%3072,m=j/32,l=j%32,offset,delta=32;
 if(m<48){
  int lane=(j/4)%32,p=j%4;
  offset=(j/128)*256+16*(lane/4+8*(p&1))+2*(lane&3)+8*(p/2);
  delta=1;
 }else if(m<72)offset=3072+(m-48)*64+l;
 else if(m<84){offset=4608+(m-72)/2*128+(m%2)*32+l;delta=64;}
 else offset=5376+(m-84)*64+l;
 dst[id]=__floats2half2_rn(w[offset],w[offset+delta]);
}
__global__ void input_series(const float*x,half*ext,const float*gain,const float*p){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=8*R)return;
 int t=i/R,r=i%R;
 if(r<channels*D&&!(t&1)){
  float a=2.5f*x[(blockIdx.y*channels+r/D)*(D+K)+cue_index(r,t)];
  ext[blockIdx.y*T*R+i]=__float2half(a*p[r*4+t/2]*gain[r%bands]);
 }
}
#ifdef SHD_PERSIST
#include "mast_persistent.cuh"
#endif
void ChaosNative::episodes(int first,int size,const float*x,float*y,float*p,uint32_t*bits,const uint32_t*map,const half*hp,int mode){
#ifdef SHD_PERSIST
 if(mode==555){
  mast_live([&](MastLink*q,int n){
   CUDA_CHECK(full_shd::native_inference(reinterpret_cast<const float*>(io_cache.get()),a.plan_.get(),a.boxes_.get(),(n+1)*T,(half*)q,
    bits,a.threshold_access_,a.inference_thresholds_.get(),a.leak_access_,a.inference_leaks_.get(),nullptr,true));
  },bits,p,a.weights_.get()+a.input_offset());
  return;
 }
#endif
 if(mode==99){
#ifdef SHD_PREPACK_IO
  io_cache.resize(shape::parameters/2);
  reorder_io<<<grid(shape::parameters/2),threads>>>(a.native_weights(),io_cache.get());
#endif
  a.external_.resize(size*T*R);a.external_.zero();
  a.boxes_.resize(size*(full_shd::native_mailbox_words()+shape::blocks));
  return;
 }
 if(mode>=0){
  if(mode!=97)input_series<<<dim3(grid(8*R),size),threads>>>(x+first*channels*(D+K),a.external_.get(),a.weights_.get()+a.input_offset(),p);
  if(mode==98)return;
  const float* weights=a.native_weights();
#ifdef SHD_PREPACK_IO
  weights=reinterpret_cast<const float*>(io_cache.get());
#endif
  CUDA_CHECK(full_shd::native_inference(weights,a.plan_.get(),a.boxes_.get(),size*T,a.external_.get(),
    bits,a.threshold_access_,a.inference_thresholds_.get(),a.leak_access_,a.inference_leaks_.get(),nullptr,true));
 }
 if(!mode||mode==97)return;
 y+=first*channels*K;
 if(mode==8||mode==-8)tensor_io<8><<<dim3(channels,size),256>>>(bits,map,p,hp,y);
 else tensor_io<16><<<dim3(channels,size),512>>>(bits,map,p,hp,y);
}
#endif
// Map a 46x12 checkpoint to a narrower timing model. Retain the leading
// slabs per block. Region and edge parameters remain indexed by ROI.
void read_width_state(std::ifstream& f,std::vector<float>& w){
 size_t i=0;
 auto take=[&](size_t n){
  if(n>w.size()-i)throw std::runtime_error("state layout");
  f.read(reinterpret_cast<char*>(w.data()+i),4*n); i+=n;
 };
 auto slabs=[&](int stride){
  for(int b=0;b<shape::blocks;b++){
   take(shape::warps_per_block*stride);
   f.seekg((12-shape::warps_per_block)*stride*4,std::ios::cur);
  }
 };
 if constexpr(shape::warps_per_block==12)take(w.size());
 else{
  slabs(shape::slab_stride);take(readout_parameters);
  slabs(24);slabs(24);take(region_parameters+bands);slabs(quant_families);
  take(w.size()-i);
 }
}
#ifdef SHD_SERVICE_STATS
extern "C" int service_counters(uint2*);
#endif
int fast_run(int argc,char**argv){
 std::setvbuf(stdout,nullptr,_IOLBF,0);
 auto graph=shape::make_graph();
 std::vector<uint32_t> map(channels*512);
 for(int i=0;i<channels*512;i++){
  auto q=graph.regions[i/32];int j=(2*(i%32)+1)*q.cells/64,nt=q.tiles*shape::tile_cells;
  int c=j<nt?(q.first_tile%shape::tiles_per_warp)*shape::tile_cells+j:
    shape::tensor_cells+(q.first_pair%shape::pairs_per_warp)*shape::pair_cells+j-nt;
#ifdef SHD_PORTS
  c=q.portal_cell%shape::cells_per_warp+i%32;
#endif
  int g=c/64;
  map[i]=(q.warp*64+32*(g/16)+c%32)*32+g%16+16*((c/32)%2);
#ifdef SHD_PORTS
  if(i%32>=30)map[i]=(q.warp*64+32)*32+14;
#endif
 }
 Device<uint32_t> dm(map.size()),bits(pitch_io*2*K);dm.upload(map.data(),map.size());
 for(int a=1;a<argc;a++){
  int code=std::stoi(argv[a]);task=code/100;chaos::load=code%100;
#ifdef SHD_RECALL
  if(code!=304&&code!=312)return 2;
#else
  if(code!=104&&code!=116&&code!=204&&code!=216)return 2;
#endif
  ChaosNative net(false);Ring ring(channels);
  auto state=net.state();std::vector<float> io(io_size);
  std::ifstream fin("out/joint"+std::to_string(code)+".bin",std::ios::binary);
  fin.read((char*)io.data(),io_size*4);read_width_state(fin,state);if(!fin)throw std::runtime_error("checkpoint");
  const bool calibrated=std::getenv("USE_IO_HEAD")!=nullptr;
  if(calibrated){
   if(std::getenv("CALIBRATE_IO"))throw std::runtime_error("choose training or deployment");
   std::ifstream h("out/cal"+std::to_string(code)+".bin",std::ios::binary);
   h.read((char*)(io.data()+enc_count),(io_size-enc_count)*4);
   if(!h)throw std::runtime_error("missing calibrated output");
  }
  net.restore(state);net.prep();
  auto samples=ring.data(201,Ntest);
  std::vector<float> out(Ntest*K*channels);
  Device<float> x(samples.size()),y(out.size()),p(io_size);
  p.upload(io.data(),io_size);x.upload(samples.data(),samples.size());
  std::vector<half> w(channels*8192);
  for(int i=0;i<int(w.size());i++)w[i]=__float2half(io[enc_count+(i/8192)*row_io+i%8192]);
  Device<half> hp(w.size());hp.upload(w.data(),w.size());
#ifdef SHD_EPISODES
  constexpr int cap=64;
  bits.resize(cap*2*K*pitch_io);
  auto batch=[&](int i,int b,int m){net.episodes(i,b,x.get(),y.get(),p.get(),bits.get(),dm.get(),hp.get(),m);};
  batch(0,cap,99);
#ifdef SHD_PERSIST
  batch(0,cap,555);continue;
#endif
#ifdef SHD_FLOW
  if(std::getenv("POSITION_TEST")){
   auto pairs=samples;
   for(int i=0;i<Ntest;i++)std::copy_n(samples.data()+(i/2)*channels*(D+K),channels*(D+K),pairs.data()+i*channels*(D+K));
   x.upload(pairs.data(),pairs.size());
   for(int size:{1,2,64}){
    for(int i=0;i<Ntest;i+=size)batch(i,size,8);
    y.download(out.data(),out.size());
    for(int pos=0;pos<2;pos++){
     std::vector<float> sub;
     for(int i=pos;i<Ntest;i+=2)sub.insert(sub.end(),out.begin()+i*channels*K,out.begin()+(i+1)*channels*K);
     auto q=quality(samples,sub);
     printf("pair %d %d %.6f %.6f\n",size,pos,q.r2[0],q.exact);
    }
   }
   x.upload(samples.data(),samples.size());
  }
#endif
#ifdef SHD_ROI_BITS
  if(std::getenv("FIT_PACKED")){
   constexpr int n=io_size-enc_count;
   Device<float> dg(io_size),mom(n),var(n);
   dg.zero();mom.zero();var.zero();
   auto valid=ring.data(101,Nval);
   std::vector<float> pred(Nval*channels*K);
   double best=1.e30;int chosen=0,step=0;
   auto refresh=[&](const std::vector<float>& weights){
    for(int j=0;j<int(w.size());j++)w[j]=__float2half(weights[enc_count+(j/8192)*row_io+j%8192]);
    hp.upload(w.data(),w.size());
   };
   std::vector<float> current(io_size);
   bool tape_fit=std::getenv("FIT_TAPE");
   bool mix=std::getenv("FIT_MIX");
   bool solo=std::getenv("FIT_SINGLE");
#if !defined(SHD_FLOW) || defined(SHD_CONTEXT)
   if(tape_fit)throw std::runtime_error("FIT_TAPE requires SHD_FLOW without SHD_CONTEXT");
#endif
   if(int(tape_fit)+int(mix)+int(solo)>1)throw std::runtime_error("select one fit mode");
   for(int e=0;e<=64;e++){
    if(e){
     auto tr=ring.data(1000+e,Ntrain);x.upload(tr.data(),tr.size());
     for(int i=0;i<Ntrain;i+=cap){
      bool single=solo||(mix&&i==0);
      if(!tape_fit&&!single)batch(i,cap,0);
      for(int j=0;j<cap;j++){
       if(single)batch(i+j,1,0);
       if(tape_fit)net.joint(i+j,x.get(),y.get(),p.get(),dg.get(),false);
       else cell_head<true,true><<<channels*K,512>>>(nullptr,nullptr,full_shd::Thresholds{},
        x.get()+(i+j)*channels*(D+K),y.get(),p.get(),dg.get(),nullptr,bits.get()+(single?0:j)*2*K*pitch_io);
       if((j+1)%Batch==0){
        ++step;
        optimize<<<grid(n),threads>>>(p.get()+enc_count,dg.get()+enc_count,mom.get(),var.get(),n,
          e<=48?.002f:.0005f,1/(1-std::pow(.9f,step)),1/(1-std::pow(.999f,step)));
       }
      }
     }
    }
    if(e%4==0){
     p.download(current.data(),io_size);refresh(current);
     x.upload(valid.data(),valid.size());
     if(solo){for(int i=0;i<Nval;i++)batch(i,1,8);}
     else batch(0,Nval,8);
     y.download(pred.data(),pred.size());
     auto q=quality(valid,pred);
     std::printf("fit %d %d %.6f %.6f\n",code,e,q.r2[0],q.exact);
     if(q.score()<best){best=q.score();chosen=e;io=current;}
    }
   }
   std::ofstream file("out/cal"+std::to_string(code)+".bin",std::ios::binary);
   file.write((char*)io.data()+4*enc_count,n*4);file.close();
   if(!file)throw std::runtime_error("save packed head");
   std::printf("selected %d %d\n",code,chosen);
   p.upload(io.data(),io_size);refresh(io);x.upload(samples.data(),samples.size());
  }
#endif
#ifdef SHD_MAST
  mast_eval("SNN",channels,x.get(),y.get(),[&](int i){batch(i,1,8);});
  continue;
#endif
#ifdef SHD_SERVICE_STATS
  batch(0,cap,8);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint2> stat(shape::warps);
  if(service_counters(stat.data()))throw std::runtime_error("service counters");
  unsigned fresh=0,empty=0;
  for(auto r:stat){fresh+=r.x;empty+=r.y;}
  std::printf("delivery %d %u %u %d\n",code,fresh,empty,shape::warps*cap*T);
  continue;
#endif
#ifdef SHD_WIDTH_BENCH
  for(int m:{98,97,-8,8}){
   batch(0,cap,m);
   cudaEvent_t start,end;
   CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&end));
   CUDA_CHECK(cudaEventRecord(start));
   for(int i=0;i<Ntest;i+=cap)batch(i,cap,m);
   CUDA_CHECK(cudaEventRecord(end));CUDA_CHECK(cudaEventSynchronize(end));
   float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
   cudaEventDestroy(start);cudaEventDestroy(end);
   std::printf("stage %d %d %d %d %.5f\n",code,shape::neurons,cap,m,ms*1000/Ntest);
  }
#endif
  for(int b:{1,4,16,64})for(int mode:{0,16,8}){
   batch(0,b,mode);
   cudaEvent_t t0,t1;CUDA_CHECK(cudaEventCreate(&t0));CUDA_CHECK(cudaEventCreate(&t1));
   CUDA_CHECK(cudaEventRecord(t0));
   for(int i=0;i<Ntest;i+=b)batch(i,b,mode);
   CUDA_CHECK(cudaEventRecord(t1));CUDA_CHECK(cudaEventSynchronize(t1));
   float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,t0,t1));cudaEventDestroy(t0);cudaEventDestroy(t1);
   std::printf("batch %d %d %d %.3f",code,b,mode,ms*1000/Ntest);
   if(mode){y.download(out.data(),out.size());auto q=quality(samples,out);std::printf(" %.6f %.6f",q.r2[0],q.exact);
#ifdef SHD_RECALL
    std::printf(" bit %.6f",q.acc);
#endif
   }
   std::puts("");
  }
  continue;
#endif
  net.fast_io(0,x.get(),y.get(),p.get(),bits.get(),dm.get(),hp.get(),99);
  auto run=[&](int i,int mode){
   if(mode==9)net.joint(i,x.get(),y.get(),p.get(),nullptr,false);
   else net.fast_io(i,x.get(),y.get(),p.get(),bits.get(),dm.get(),hp.get(),mode);
  };
  const bool adapt=std::getenv("CALIBRATE_IO")!=nullptr;
  if(adapt){
   constexpr int count=io_size-enc_count;
   Device<float> grad(io_size),m(count),v(count);
   grad.zero();m.zero();v.zero();
   double best=1e9;int epoch=0;
   auto val=ring.data(101,Nval);
   std::vector<float> pred(Nval*channels*K);
   for(int e=0;e<=8;e++){
    if(e){
     auto train=ring.data(e,Ntrain);x.upload(train.data(),train.size());
     for(int i=0;i<Ntrain;i++){
      run(i,0);
      cell_head<true,true><<<channels*K,512>>>(nullptr,nullptr,full_shd::Thresholds{},
        x.get()+i*channels*(D+K),y.get(),p.get(),grad.get(),nullptr,bits.get(),dm.get());
      if((i+1)%Batch==0){
       int b=((e-1)*Ntrain+i+1)/Batch;
       optimize<<<grid(count),threads>>>(p.get()+enc_count,grad.get()+enc_count,m.get(),v.get(),count,
        .001f,1/(1-std::pow(.9f,b)),1/(1-std::pow(.999f,b)));
      }
     }
    }
    x.upload(val.data(),val.size());
    for(int i=0;i<Nval;i++)run(i,1);
    y.download(pred.data(),pred.size());
    auto q=quality(val,pred);
    std::printf("val %d %d %.6f %.6f\n",code,e,q.r2[0],q.exact);
    if(q.score()<best){best=q.score();epoch=e;p.download(io.data(),io_size);}
   }
   std::ofstream file("out/cal"+std::to_string(code)+".bin",std::ios::binary);
   file.write((char*)io.data()+4*enc_count,count*4);file.close();
   if(!file)throw std::runtime_error("write head");
   std::printf("selected %d %d\n",code,epoch);
   for(int i=0;i<int(w.size());i++)w[i]=__float2half(io[enc_count+(i/8192)*row_io+i%8192]);
   hp.upload(w.data(),w.size());p.upload(io.data(),io_size);x.upload(samples.data(),samples.size());
  }
  for(int mode:{9,0,1,2,3,-1,-2,-3}){
   if((adapt||calibrated)&&mode!=3)continue;
   for(int j=0;j<8;j++)run(j,mode);
   cudaEvent_t b,e;CUDA_CHECK(cudaEventCreate(&b));CUDA_CHECK(cudaEventCreate(&e));
   CUDA_CHECK(cudaEventRecord(b));
   for(int j=0;j<Ntest;j++)run(j,mode);
   CUDA_CHECK(cudaEventRecord(e));CUDA_CHECK(cudaEventSynchronize(e));
   float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,b,e));cudaEventDestroy(b);cudaEventDestroy(e);
   std::printf("bench %d %d %.3f",code,mode,1000*ms/Ntest);
   if(mode>0){
    y.download(out.data(),out.size());auto q=quality(samples,out);
    std::printf(" r2 %.5f exact %.5f f1 %.5f",q.r2[0],q.exact,q.f1);
   }
   std::puts("");
  }
  if(adapt||calibrated)continue;
  // All three heads see exactly the same event buffer here.
  std::vector<float> ref(channels*K);
  run(0,-1);y.download(ref.data(),ref.size());
  for(int m:{-2,-3}){
   run(0,m);y.download(out.data(),ref.size());float mx=0;
   for(int i=0;i<int(ref.size());i++)mx=std::max(mx,std::abs(out[i]-ref[i]));
   std::printf("same_bits %d %d max_abs %g\n",code,m,mx);
  }
 }
 return 0;
}


