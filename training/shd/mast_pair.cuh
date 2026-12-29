// Two successive 32-tick forward calls. The loss is on the second only.
static bool prefix=false;
#ifdef SHD_EI
#include "mast_ei.cuh"
#endif
#ifdef SHD_WHOLE
#include "mast_global.cuh"
#endif
#ifdef SHD_CRITICAL
#include "mast_critical.cuh"
#endif
#ifdef SHD_PROBE
#include "mast_probe.cuh"
#endif
void ChaosNative::continuous(int i,const float*x,float*y,float*p,float*g){
 static const bool through=getenv("THROUGH")!=nullptr;
 constexpr size_t N=shape::neurons;
 static Device<float> savedV(N),savedX(channels*28);
 static Device<unsigned> savedS(N);
 static Device<half> savedA(R);
 a.tape_.resize(2*T*N);a.resumed_voltage_.resize(N);a.resumed_spikes_.resize(N);
 a.stream_activity_.resize(R);a.initial_activity_.resize(R);
 a.relay_carry_.resize(full_shd::native_forward_relay_words());
 auto v=a.final_v_.get(),pv=a.resumed_voltage_.get();
 auto s=a.final_spikes_.get(),ps=a.resumed_spikes_.get();
 if(i&1){std::swap(v,pv);std::swap(s,ps);}
 if(prefix){
  CUDA_CHECK(cudaMemcpyAsync(savedV.get(),pv,N*4,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpyAsync(savedS.get(),ps,N*4,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpyAsync(savedA.get(),a.stream_activity_.get(),R*2,cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpyAsync(savedX.get(),x,channels*28*4,cudaMemcpyDeviceToDevice));
 }
 if(g)CUDA_CHECK(cudaMemcpyAsync(a.initial_activity_.get(),a.stream_activity_.get(),R*2,cudaMemcpyDeviceToDevice));
 full_shd::ForwardCarry carry{i?pv:nullptr,i?ps:nullptr,a.stream_activity_.get(),a.relay_carry_.get()};
 auto gain=a.weights_.get()+a.input_offset();
 inject_io<false><<<grid(T*R),threads>>>(x,a.external_.get(),gain,p,nullptr,nullptr,nullptr);
 auto dt=a.dynamics_tape();auto tr=a.transport(i*T);
#ifdef SHD_DELIVERY
 if(!delivery_training)tr={};
#endif
 auto tape=a.tape_.get();
#ifdef SHD_CRITICAL
 if(critical_mode){
  if(i>=4){
   int frame=i-4;
   if(!frame){
    static Device<unsigned> relay(full_shd::native_forward_relay_words());
    auto snapshot=[](void* saved,void* active,size_t bytes){
     if(critical_mode!=-1)std::swap(saved,active);
     CUDA_CHECK(cudaMemcpyAsync(saved,active,bytes,cudaMemcpyDeviceToDevice));
    };
    snapshot(savedV.get(),pv,N*4);snapshot(savedS.get(),ps,N*4);
    snapshot(savedA.get(),a.stream_activity_.get(),R*2);
    snapshot(relay.get(),a.relay_carry_.get(),full_shd::native_forward_relay_words()*4);
   }
   if(critical_mode==-1||critical_mode>=3)tr.observed=trace_buf+frame*full_shd::transport_observation_words(T);
   if(critical_mode>=3)tr.tick_origin+=1u<<26;
   if(!frame && (critical_mode==2||critical_mode>=4))
    perturb<<<552,32>>>(ps,critical_mode,crit_stats);
  }
 }
#endif
 if(g){
  dt.adaptation+=T*R;dt.incoming+=T*R;dt.portal_count+=T*R;
  tr.published_masks+=full_shd::transport_mask_words(T);
  tr.observed+=full_shd::transport_observation_words(T);
  tape+=T*N;
 }
 CUDA_CHECK(full_shd::native_forward(a.native_weights(),a.plan_.get(),a.boxes_.get(),v,s,T,a.external_.get(),tape,
  nullptr,a.thresholds(),a.leaks(),a.dynamics(),
#if defined(SHD_CRITICAL) || defined(SHD_PROBE)
  dt,
#else
  (g||prefix
#ifdef SHD_EI
    ||ei_record
#endif
  )?dt:full_shd::DynamicsTape{},
#endif
  tr,carry));
 if(!g){
#ifdef SHD_EI
  if(ei_record){
   if(ei_frame>=0)ei_count<<<dim3(552,T),128>>>(tape,a.thresholds(),ei_cells,ei_sums+ei_frame*T*552);
   return;
  }
#endif
#ifdef SHD_CRITICAL
  if(critical_mode){
   if(i>=4)compare_spikes<<<dim3(552,32),128>>>(tape,a.thresholds(),ref_buf+(i-4)*T*(N/32),crit_stats+(i-4)*T*5,critical_mode);
   return;
  }
#endif
#ifdef SHD_PROBE
  if(probe_out)probe_counts<<<R,256>>>(tape,a.regions_.get(),a.thresholds(),probe_out);
#endif
#ifdef SHD_WHOLE
  if(!prefix&&!delivery_training)global_head(tape,a.thresholds(),x,y,p,nullptr,nullptr);
#else
  if(!prefix
#ifdef SHD_RESTART
     &&!delivery_training
#endif
  )cell_head<false><<<channels*K,512>>>(tape,a.regions_.get(),a.thresholds(),x,y,p,nullptr,nullptr);
#endif
  return;
 }
 a.regional_error_.resize(2*T*N);a.regional_error_.zero();
#ifdef SHD_WHOLE
 global_head(tape,a.thresholds(),x,y,p,g,a.regional_error_.get()+(through?T*N:0));
#else
 cell_head<true><<<channels*K,512>>>(tape,a.regions_.get(),a.thresholds(),x,y,p,g,a.regional_error_.get()+(through?T*N:0));
#endif
 full_shd::DetachedBoundary init{through?savedV.get():pv,through?savedS.get():ps,through?savedA.get():a.initial_activity_.get()};
 a.backward_adaptive({a.tiles_.get(),a.pairs_.get(),a.roi_.get(),a.targets_.get()},through?2*T:T,(i-int(through))*T,init,true,through?0:T);
 auto adj=a.current_adjoint_.get();
#ifdef SHD_PROBE
 probe_gradient(a.delta_.get(),a.regions_.get());
#endif
 if(through)inject_io<true><<<grid(T*R),threads>>>(savedX.get(),nullptr,gain,p,adj,a.gradient_.get()+a.input_offset(),g);
 inject_io<true><<<grid(T*R),threads>>>(x,nullptr,gain,p,adj+(through?T*R:0),a.gradient_.get()+a.input_offset(),g);
}
