// CUDA runtime full-state host driver. Build with nvcc -std=c++20
// --prec-div=true --ftz=false --fmad=false -O3 ... -lgmpxx -lgmp.
// No device allocation or host readback inside the successful step loop.
#include <cuda_runtime.h>
#include "apq_device_kernel.cu"
#define main old_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
struct CudaErr:runtime_error{cudaError_t code;CudaErr(cudaError_t e,const char*where):runtime_error(string(where)+": "+cudaGetErrorString(e)),code(e){}};
void ck(cudaError_t e,const char*where){if(e!=cudaSuccess)throw CudaErr(e,where);}
#define CK(x) ck((x),#x)
struct DeviceMem{
 vector<void*> ptr;size_t bytes=0;
 ~DeviceMem(){for(auto p:ptr)cudaFree(p);}
 template<class T>T*alloc(size_t n){if(!n)return nullptr;if(n>SIZE_MAX/sizeof(T))throw overflow_error("device allocation");T*p=nullptr;CK(cudaMalloc((void**)&p,n*sizeof(T)));ptr.push_back(p);bytes+=n*sizeof(T);return p;}
 template<class T>T*copy(const T*data,size_t n){T*p=alloc<T>(n);if(n)CK(cudaMemcpy(p,data,n*sizeof(T),cudaMemcpyHostToDevice));return p;}
 template<class T>T*copy(const vector<T>&v){return copy(v.data(),v.size());}
};
template<class F,class Count> struct Driver{
 using S=APQSeqD<F,Count>;string cp,abi;QDec model_ref;DeviceMem persistent;APQModelD dm{};int threads=0,active_blocks=0,sm=0;cudaDeviceProp prop{};
 Driver(string c,string a):cp(c),abi(a),model_ref(c,a){
  auto&b=model_ref.B;vector<APQExpertD>eg;for(auto&e:model_ref.m.e)eg.push_back({e.a,e.g,e.b,e.ppm,(uint16_t)e.k});
  dm={(uint32_t)b.K,(uint32_t)b.M,(uint32_t)b.root,(uint32_t)eg.size(),(uint32_t)model_ref.P.size(),b.w==2?persistent.copy(b.g16):nullptr,b.w==4?persistent.copy(b.g32):nullptr,persistent.copy(b.o),persistent.copy(b.Qv),persistent.copy(eg)};
  int dev;CK(cudaGetDevice(&dev));CK(cudaGetDeviceProperties(&prop,dev));sm=prop.multiProcessorCount;
  int min_grid;CK(cudaOccupancyMaxPotentialBlockSize(&min_grid,&threads,apq_generate_kernel<F,Count>,0,256));CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks,apq_generate_kernel<F,Count>,threads,0));
 }
 S make(DeviceMem&mem,const uint8_t*prompt,size_t pre,size_t gen){
  // Exactly the canonical APQ prefill; copied used entries only, arena cap reserved.
  QDec d(cp,abi);for(size_t i=0;i<pre;i++)d.observe(prompt[i]);
  S s{};s.q=d.q;s.len=pre;s.cap=s.goal=pre+gen;
  auto copy_count=[&](const vector<U>&a){vector<Count>v;v.reserve(a.size());for(auto x:a){if(x>numeric_limits<Count>::max())throw overflow_error("count width");v.push_back((Count)x);}return mem.copy(v);};
  s.n=copy_count(d.N);s.c=copy_count(d.C);s.global=copy_count(d.Y);s.tickets=mem.copy(d.tickets);
  s.tape=mem.alloc<uint8_t>(s.cap);if(pre)CK(cudaMemcpy(s.tape,prompt,pre,cudaMemcpyHostToDevice));
  vector<APQPpmD>p;size_t pathcap=1;
  for(auto&u:d.P){auto&x=*u;if(x.r.size()>UINT32_MAX||x.D<0)throw overflow_error("PPM physical arena");
   APQRec*r=mem.alloc<APQRec>(x.r.size());static_assert(sizeof(APQRec)==sizeof(ppm_native::Rec));
   CK(cudaMemcpy(r,x.r.data(),x.used*sizeof(APQRec),cudaMemcpyHostToDevice));p.push_back({r,x.used,(uint32_t)x.r.size(),x.D,x.dropped});pathcap=max(pathcap,size_t(x.D)+1);}
  s.ppm=mem.copy(p);s.coef=mem.alloc<APQCoefD<F>>(dm.J);s.ppm_law=mem.alloc<APQI<F>>(size_t(dm.P)*256);s.scores=mem.alloc<APQI<F>>(256);s.masses=mem.alloc<APQI<F>>(dm.J);s.path=mem.alloc<uint32_t>(pathcap);s.path_cap=pathcap;s.seen=mem.alloc<bool>(256);s.projected=mem.alloc<int>(dm.J);
  return s;
 }
 struct Result{size_t n,generated,device_bytes,fallbacks;uint64_t rank_cert,commit_cert;double prep,launch,fallback,transfer,verify,complete;};
 Result batch(const vector<uint8_t>&raw,size_t offset,size_t B,size_t pre,size_t gen,bool verify){
  DeviceMem mem;auto begin=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-begin).count();};
  vector<S>s;for(size_t i=0;i<B;i++)s.push_back(make(mem,raw.data()+(offset+i)*pre,pre,gen));
  S*dev=mem.copy(s);uint8_t*row=mem.alloc<uint8_t>(dm.J);int*ok=mem.alloc<int>(1);
  double prep=elapsed(),launch=0,fb=0,copy=0,check=0;size_t forced=0;uint64_t ranks=0,posts=0;
  while(true){
   double t=elapsed();apq_generate_kernel<F,Count><<<(unsigned)B,threads>>>(dm,dev,(uint32_t)B);CK(cudaGetLastError());CK(cudaDeviceSynchronize());launch+=elapsed()-t;
   t=elapsed();CK(cudaMemcpy(s.data(),dev,B*sizeof(S),cudaMemcpyDeviceToHost));copy+=elapsed()-t;
   bool done=true;
   for(size_t i=0;i<B;i++){auto&z=s[i];if(z.status==4){if(z.len!=z.goal)throw runtime_error("unexpected done");continue;}done=false;
    if(z.status!=1&&z.status!=2)throw runtime_error("invalid state or resource stop");
    t=elapsed();vector<uint8_t>prefix(z.len);CK(cudaMemcpy(prefix.data(),z.tape,z.len,cudaMemcpyDeviceToHost));
    QDec exact(cp,abi);for(auto y:prefix)exact.observe(y);
    if(exact.q!=z.q)throw runtime_error("prefix state mismatch");
    int q=exact.q,y;if(z.status==1)y=exact.step();else{y=z.held_y;exact.observe(y);}
    CK(cudaMemcpy(row,exact.tickets.data()+size_t(q)*dm.J,dm.J,cudaMemcpyHostToDevice));
    apq_resume_kernel<F,Count><<<1,1>>>(dm,dev,i,z.len,y,row,ok);CK(cudaGetLastError());int accept;CK(cudaMemcpy(&accept,ok,sizeof(int),cudaMemcpyDeviceToHost));if(!accept)throw runtime_error("fallback epoch rejected");forced++;fb+=elapsed()-t;
   }
   if(done)break;
  }
  vector<vector<uint8_t>>out(B);double t=elapsed();for(size_t i=0;i<B;i++){auto&z=s[i];out[i].resize(gen);CK(cudaMemcpy(out[i].data(),z.tape+pre,gen,cudaMemcpyDeviceToHost));ranks+=z.fast_rank;posts+=z.fast_commit;}copy+=elapsed()-t;
  double complete=elapsed();
  if(verify){t=elapsed();for(size_t i=0;i<B;i++){QDec d(cp,abi);for(size_t k=0;k<pre;k++)d.observe(raw[(offset+i)*pre+k]);for(auto y:out[i])if(d.step()!=y)throw runtime_error("GPU greedy mismatch");
    vector<uint8_t>actual(d.tickets.size());CK(cudaMemcpy(actual.data(),s[i].tickets,actual.size(),cudaMemcpyDeviceToHost));if(actual!=d.tickets)throw runtime_error("GPU ticket mismatch");}
   check=elapsed()-t;}
  return {B,B*gen,mem.bytes,forced,ranks,posts,prep,launch,fb,copy,check,complete};
 }
};
template<class F,class Count> int run(int argc,char**argv){
 auto outer_start=chrono::steady_clock::now();string cp=argv[1],abi=argv[2];ifstream f(argv[3],ios::binary);vector<uint8_t>raw((istreambuf_iterator<char>(f)),{});size_t pre=stoull(argv[4]),gen=stoull(argv[5]);if(!pre||!gen||gen>SIZE_MAX-pre||pre+gen>numeric_limits<Count>::max()||raw.size()<pre)throw runtime_error("invalid horizon or prompt");
 Driver<F,Count>d(cp,abi);if(d.dm.P&&pre+gen>uint64_t(UINT32_MAX)-256)throw runtime_error("PPM count/escape denominator horizon requires wide backend");size_t asked=stoull(argv[6]),available=raw.size()/pre;if(!asked)asked=min<size_t>(available,size_t(d.sm)*d.active_blocks);asked=min<size_t>(asked,available);bool verify=argc>8;
 if(!asked||asked>SIZE_MAX/gen)throw runtime_error("empty or overflow workload");size_t start=0,chunk=min<size_t>(asked,d.prop.maxGridSize[0]);double total=0,verification=0;
 while(start<asked){size_t B=min(chunk,asked-start);typename Driver<F,Count>::Result r;
  try{r=d.batch(raw,start,B,pre,gen,verify);}catch(const CudaErr&e){if(e.code!=cudaErrorMemoryAllocation||B==1)throw;chunk=B/2;continue;}
  start+=B;total+=r.complete;verification+=r.verify;cout<<setprecision(15)<<"{\"device\":\""<<d.prop.name<<"\",\"sm\":"<<d.sm<<",\"threads\":"<<d.threads<<",\"pred_active_blocks_per_sm\":"<<d.active_blocks<<",\"precision\":"<<numeric_limits<F>::digits<<",\"count_bytes\":"<<sizeof(Count)<<",\"batch\":"<<r.n<<",\"generated\":"<<r.generated<<",\"static_device_bytes\":"<<d.persistent.bytes<<",\"state_workspace_bytes\":"<<r.device_bytes<<",\"rank_cert\":"<<r.rank_cert<<",\"commit_cert\":"<<r.commit_cert<<",\"fallbacks\":"<<r.fallbacks<<",\"prefill_transfer_sec\":"<<r.prep<<",\"launch_sec\":"<<r.launch<<",\"fallback_sec\":"<<r.fallback<<",\"transfer_sec\":"<<r.transfer<<",\"complete_sec\":"<<r.complete<<",\"verify_sec\":"<<r.verify<<",\"verified\":"<<(verify?"true":"false")<<",\"complete_bytes_per_sec\":"<<r.generated/r.complete<<"}"<<endl;
 }double outer=chrono::duration<double>(chrono::steady_clock::now()-outer_start).count();cout<<"{\"workload_sequences\":"<<asked<<",\"complete_batch_sec\":"<<total<<",\"outer_wall_sec\":"<<outer<<",\"verification_sec\":"<<verification<<",\"cold_wall_excluding_verification_sec\":"<<outer-verification<<",\"complete_raw_bytes_per_sec\":"<<asked*gen/(outer-verification)<<"}"<<endl;return 0;
}
int main(int argc,char**argv){try{if(argc<8)throw runtime_error("cp abi raw pre gen batch(0=occupancy) float|double [verify]");size_t a=stoull(argv[4]),b=stoull(argv[5]);if(b>SIZE_MAX-a)throw overflow_error("horizon");size_t H=a+b;if(H<=UINT32_MAX){if(string(argv[7])=="float")return run<float,uint32_t>(argc,argv);return run<double,uint32_t>(argc,argv);}if(string(argv[7])=="float")return run<float,uint64_t>(argc,argv);return run<double,uint64_t>(argc,argv);}catch(const exception&e){cerr<<e.what()<<endl;return 1;}}
