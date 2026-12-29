// Deliberate measurement, separate from the production policy.
#pragma once
struct Sensor {
    using Clock=int(*)(void*,unsigned,unsigned*);
    void* lib=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL);
    int(*done)()=nullptr;
    Clock read=nullptr;
    void* handle=nullptr;
    U mhz=0;
    Sensor(){
        if(!lib)return;
        auto init=(int(*)())dlsym(lib,"nvmlInit_v2");
        auto stop=(int(*)())dlsym(lib,"nvmlShutdown");
        auto get=(int(*)(const char*,void**))dlsym(lib,"nvmlDeviceGetHandleByPciBusId_v2");
        auto clk=(Clock)dlsym(lib,"nvmlDeviceGetClockInfo");
        if(!init||!stop||!get||!clk||init()!=0)return;
        done=stop;
        int id;char bus[64]={};
        CUDA(cudaGetDevice(&id));CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),id));
        if(get(bus,&handle)==0)read=clk;
    }
    ~Sensor(){if(done)done();if(lib)dlclose(lib);}
    void snapshot(){
        mhz=0;
        unsigned x=0;
        // NVML_CLOCK_SM is 1. The value is a snapshot, not an integrated
        // counter. Accept it only if the GPU end event is still pending.
        if(read&&read(handle,1,&x)==0&&cudaEventQuery(runner().end)==cudaErrorNotReady)mhz=x;
    }
};

int comparison(Bench& b,const vector<Trial>& all,const vector<U>& old,
               U ticks,U pairs,U warm,const string& path){
    auto& m=b.m;
    auto prior=dispatch(true,false);
    Trial relay("cover",lift_fn(),prior.physical_warps,blocks*m.sheets,m.sheets,prior.shared);
    relay.describe();
    require(relay.fits(),"resident relay does not fit");
    b.paired_storage.reset(new DeviceBuffer<U>(old.size()));
    upload(b.paired_storage->data,old);
    auto decision=adapt(b,all,ticks,A(warm)+pairs,warm,path);
    vector<Trial> tests={relay,all[decision.action]};
    // Same compute warps per CTA as the relay, without the relay warp.
    // One scheduling control, not a scan to pick the fastest trial.
    for(auto& t:all)if(t.name=="sync"&&t.width==block_warps){
        if(t.name!=tests[1].name||t.width!=tests[1].width)tests.push_back(t);
    }
    std::vector<size_t> perm(tests.size());std::iota(perm.begin(),perm.end(),0);
    std::mt19937 rng(b.seed);
    unsigned mw=power_limit();
    Sensor sensor;
    b.sample=[&]{sensor.snapshot();};
    logrow("TRIALS",m.sheets,ticks,pairs,b.seed,warm,mw,STRING_STUDY(STUDY_BUILD_ID));
    for(size_t j:perm)logrow("ARM",j,tests[j].name,tests[j].width,tests[j].ctas);
    std::ostringstream output;output<<std::setprecision(12);
    for(int64_t r=-int64_t(warm);r<int64_t(pairs);++r){
        std::shuffle(perm.begin(),perm.end(),rng);
        for(auto j:perm){
            if(r<0&&j==1&&size_t(r+warm)<decision.device.size())continue;
            auto& t=tests[j];auto begin=StudyClock::now();
            double us=b.run(t,ticks),wall=elapsed(begin);
            if(r>=0)t.times.push_back(us);
            output<<"PAIR,"<<r<<','<<j<<','<<us<<','<<wall<<','<<sensor.mhz<<'\n';
        }
    }
    b.sample=nullptr;
    std::cout<<output.str();
    for(size_t j=0;j<tests.size();j++){
        auto& t=tests[j];double us=median(t.times);
        logrow("ARM_RATE",j,t.name,t.width,m.neurons,m.directed,m.connected,us,ticks*1e-6*m.neurons/us);
    }
    // All clocked controls must give the same answer. The relay may
    // change the trajectory, even with exactly the same connection lists.
    Last exact;b.run(tests[1],ticks,&exact);
    for(size_t j=0;j<tests.size();j++)if(j!=1){
        Last z;b.run(tests[j],ticks,&z);z.compare(exact,"arm_"+std::to_string(j),j>1);
    }
    logrow("PAIR_END",pairs);
    return 0;
}
