// Model-independent recurrent timing. External currents are already on device.
// Every tick has an independent current at each ROI. No task encoder or classifier.
extern "C" int shd_stream_layout();
void ChaosNative::stream_check(int tag){
 auto w=state();
 std::ifstream ck("out/joint"+std::to_string(tag)+".bin",std::ios::binary);
 ck.seekg(io_size*sizeof(float));
 read_width_state(ck,w);
 if(!ck)throw std::runtime_error("weights");
 restore(w);prep();
 io_cache.resize(shape::parameters/2);
 reorder_io<<<grid(shape::parameters/2),threads>>>(a.native_weights(),io_cache.get());
 const bool stripe=shd_stream_layout()&2;
 const bool sampled=shd_stream_layout()&1;
 const int pitch=sampled?R:shape::warps*64;
 for(int n:{32,256,2048,8192}){
  int reps=std::max(5,8192/n);
  Device<uint32_t> output(n*pitch);
  Device<half> input(n*R);
  std::vector<half> ext(n*R);
  std::mt19937 gen(37);
  for(int t=0;t<n;t++)for(int r=0;r<R;r++)
   ext[stripe?r*n+t:t*R+r]=__float2half(float(1+gen()%512)/512.f);
  input.upload(ext.data(),ext.size());
  auto launch=[&](){
   CUDA_CHECK(full_shd::native_inference(reinterpret_cast<float*>(io_cache.get()),a.plan_.get(),a.boxes_.get(),
         n,input.get(),output.get(),a.threshold_access_,a.inference_thresholds_.get(),a.leak_access_,a.inference_leaks_.get(),nullptr,true));
  };
  launch();launch();
  cudaEvent_t start,end;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(start));
  for(int j=0;j<reps;j++)launch();
  CUDA_CHECK(cudaEventRecord(end));CUDA_CHECK(cudaEventSynchronize(end));
  float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
  cudaEventDestroy(start);cudaEventDestroy(end);
  std::vector<uint32_t> last(pitch);
  CUDA_CHECK(cudaMemcpy(last.data(),output.get()+(n-1)*pitch,pitch*4,cudaMemcpyDeviceToHost));
  int active=0;for(auto v:last)active+=__builtin_popcount(v);
  std::printf("stream %d %d %d %d %d %.5f %.6f %d\n",tag,int(stripe),pitch,n,reps,ms*1000/reps,
   double(shape::neurons)*n*reps/(ms*1.e9),active);
 }
}
