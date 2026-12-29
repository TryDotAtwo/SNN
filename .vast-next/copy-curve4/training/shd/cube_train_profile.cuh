// Optional decomposition of steady-state per-parent training. CUDA events
// include idle stream time during host work between submissions.
class CubeTrainProfile {
    static constexpr int N=11;
    Event events[N];
    double us[N-1]{};
    unsigned done=0;
    bool enabled=std::getenv("CUBE_TRAIN_PROFILE")!=nullptr;
    bool active=false;
public:
    void begin(){
        active=enabled && done>=32 && done<288;
        if(enabled) ++done;
        mark(0);
    }
    void mark(int i){
        if(active) CUDA_CHECK(cudaEventRecord(events[i].get()));
    }
    void finish(){
        if(!active) return;
        mark(N-1);
        CUDA_CHECK(cudaEventSynchronize(events[N-1].get()));
        for(int i=0;i<N-1;++i){
            float ms=0;
            CUDA_CHECK(cudaEventElapsedTime(&ms,events[i].get(),events[i+1].get()));
            us[i]+=ms*1000;
        }
        active=false;
        if(done==288){
            const char* names[]={"upload_stimulus","native_forward","pool_spikes","download_host_head_upload",
                "adjoint_setup","backward_local","portal_adjoint","backward_with_weight_grads","edge_grads","drive_adam_download"};
            for(int i=0;i<N-1;++i)
                std::fprintf(stderr,"train_profile,%s,%.4f\n", names[i],us[i]/256.);
        }
    }
};
