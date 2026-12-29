#pragma once
#include "valuation.hpp"

using StudyClock=std::chrono::steady_clock;
double elapsed(StudyClock::time_point from){
    return std::chrono::duration<double,std::micro>(StudyClock::now()-from).count();
}

// Return the enforced power limit of this CUDA device without persisting
// device addresses, serial numbers or account details in the profile.
unsigned power_limit(){
    void* lib=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL);
    if(!lib)return 0;
    using Get=int(*)(void*,unsigned*);
    auto init=(int(*)())dlsym(lib,"nvmlInit_v2");
    auto done=(int(*)())dlsym(lib,"nvmlShutdown");
    auto get=(int(*)(const char*,void**))dlsym(lib,"nvmlDeviceGetHandleByPciBusId_v2");
    auto limit=(Get)dlsym(lib,"nvmlDeviceGetEnforcedPowerLimit");
    unsigned answer=0;
    if(init&&done&&get&&limit&&init()==0){
        int device=0;char id[64]={};void* h=nullptr;
        CUDA(cudaGetDevice(&device));
        CUDA(cudaDeviceGetPCIBusId(id,sizeof(id),device));
        if(!get(id,&h)&&limit(h,&answer))answer=0;
        done();
    }
    dlclose(lib);
    return answer;
}
#define STRING_STUDY_(x) #x
#define STRING_STUDY(x) STRING_STUDY_(x)
string signature(const Bench& b,const vector<Trial>& trials,U ticks,unsigned mw) {
    const auto& d=runner().device;
    int driver=0,runtime=0;
    CUDA(cudaDriverGetVersion(&driver));CUDA(cudaRuntimeGetVersion(&runtime));
    std::ostringstream key;
    key<<STRING_STUDY(STUDY_BUILD_ID)<<'/'<<runtime<<'/'<<driver<<'/'<<mw
       <<'/'<<d.major<<'/'<<d.minor<<'/'<<d.multiProcessorCount<<'/'<<d.regsPerMultiprocessor
       <<'/'<<d.warpSize<<'/'<<d.l2CacheSize<<'/'<<d.memoryBusWidth<<'/'<<d.memoryClockRate
       <<'/'<<d.clockRate<<'/'<<d.sharedMemPerMultiprocessor<<'/'<<d.totalGlobalMem
       <<'/'<<ticks<<'/'<<b.seed<<'/'<<b.m.identity<<'/';
    for(auto& t:trials)key<<t.name<<':'<<t.width<<':'<<t.cfg.regs<<':'<<t.cfg.local_bytes
                          <<':'<<t.cfg.blocks_per_sm<<':'<<t.shared<<'.';
    for(auto& t:trials)if(t.linked)key<<"/link/"<<t.linked->identity;
    return key.str();
}
vector<Panel> history(const string& path,const Bench& b,const vector<Trial>& trials,U ticks,
                      size_t cold,A requests,A spend){
    for(auto& t:trials)if(t.linked&&!t.linked->identity_valid){
        logrow("EVIDENCE_MISS","unknown_cohort_power");
        return {};
    }
    std::ifstream in(path);
    if(!in)return {};
    auto begin=StudyClock::now();
    unsigned mw=0;double lookup=0;string key,line0,extra;
    std::getline(in,line0);
    std::istringstream meta(line0);
    if(!(meta>>mw>>lookup)||(meta>>extra)||!mw||!std::isfinite(lookup)||lookup<=0||
       !std::getline(in,key)||key!=signature(b,trials,ticks,mw)){
        logrow("EVIDENCE_MISS","context");
        return {};
    }
    vector<Panel> rows;
    string line;
    while(std::getline(in,line)){
        Panel row(trials.size());
        std::istringstream fields(line);
        bool ok=true;
        for(auto v:{&row.observe,&row.future})for(double& x:*v)
            if(!(fields>>x)||!(x>0&&std::isfinite(x)))ok=false;
        string extra;
        if(!ok||(fields>>extra)){logrow("INVALID_EVIDENCE");return {};}
        rows.push_back(std::move(row));
    }
    if(!in.eof()){logrow("UNREADABLE_EVIDENCE");return {};}
    if(rows.empty())return rows;
    // A previous full power-limit query has measurable wall cost. Reject
    // a stale input before touching NVML. Under the recorded operating
    // scenarios compare using the file against the structural action, not
    // against the winner of a new search. Charge the measured parsing and
    // policy evaluation cost again as a forecast of another decision.
    Policy provisional(rows,trials.size(),cold);
    auto evaluate=StudyClock::now();
    auto opt=provisional.after_start(requests,spend);
    // A query compares with deploying without this evidence. Charge
    // another decision only when taking a warm observation. Track file
    // handling once more as the forecast cost of using the matched rows.
    const double probe_value=std::max(0.,opt.gain-elapsed(evaluate));
    double base=0;
    for(auto& row:rows)base+=row.future[cold];
    base/=rows.size();
    double fee=lookup+elapsed(begin);
    double gross=std::max(0.,(base-provisional.best)*requests)+probe_value;
    logrow("LOOKUP",rows.size(),gross,fee,gross>0?fee/gross:INFINITY);
    if(gross<=fee){
        logrow("EVIDENCE_SKIP","not_amortized");
        return {};
    }
    auto check=StudyClock::now();
    unsigned current=power_limit();
    logrow("LIMIT_US",elapsed(check));
    if(current!=mw){
        logrow("EVIDENCE_MISS","power",mw,current);
        return {};
    }
    logrow("EVIDENCE",rows.size(),mw);
    return rows;
}
