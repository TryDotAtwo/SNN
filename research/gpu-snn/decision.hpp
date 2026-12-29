// Finite empirical Bayes policy for repeated requests. Included in the
// study namespace. No CUDA calls and no device or graph identities here.
#pragma once

struct Panel {
    vector<double> observe, future;
    explicit Panel(size_t n):observe(n),future(n){}
};
struct Option {
    size_t action=0;
    double threshold=0, information=0, increment=0, gain=0;
};
struct Policy {
    const vector<Panel>& data;
    vector<size_t> support;
    vector<unsigned char> spent;
    size_t choice;
    double best=0, perfect=0, bound=0, minimum=0, maximum=0;
    explicit Policy(const vector<Panel>& rows, size_t count, size_t cold):
        data(rows),support(rows.size()),spent(count),choice(cold){
        std::iota(support.begin(),support.end(),size_t(0));
    }
    // Make no observation when only selecting from prior evidence. Request
    // times are measured in wall microseconds. The panel's observation and
    // deployment columns are distinct. A plan is a path plus a CTA layout.
    Option step(A remaining,bool can_learn){
        Option next;
        if(support.empty())return next;
        const size_t actions=spent.size();
        const double n=support.size();
        vector<double> cost(actions),probe(actions),regret(actions);
        double oracle=0;
        for(auto i:support){
            auto& row=data[i];
            const double lo=*std::min_element(row.future.begin(),row.future.end());
            oracle+=lo;
            for(size_t a=0;a<actions;a++){
                cost[a]+=row.future[a];
                probe[a]+=row.observe[a];
                regret[a]=std::max(regret[a],row.future[a]-lo);
            }
        }
        choice=std::min_element(cost.begin(),cost.end())-cost.begin();
        best=cost[choice]/n;
        minimum=INFINITY;maximum=0;
        for(auto i:support){
            minimum=std::min(minimum,data[i].future[choice]);
            maximum=std::max(maximum,data[i].future[choice]);
        }
        perfect=std::max(0.,(cost[choice]-oracle)/n);
        bound=*std::min_element(regret.begin(),regret.end());
        if(!can_learn||remaining<=1||!bound||support.size()==1)return next;
        vector<double> below(actions),above(actions);
        // Counterfactual: execute all remaining requests with the best
        // available action. A probe itself produces one requested output.
        // Feedback is the sign of its timing innovation relative to the
        // predictive mean. We model only that bit, never round a duration
        // to an exact scenario. No pseudocounts, thresholds or odds fitted
        // to a winning device. Outcomes with identical signs give no value.
        for(size_t e=0;e<actions;e++){
            if(spent[e])continue;
            const double observed=probe[e]/n;
            const double premium=std::max({0.,observed-best,cost[e]/n-best});
            if((remaining-1)*perfect<=premium)continue;
            std::fill(below.begin(),below.end(),0.);
            std::fill(above.begin(),above.end(),0.);
            size_t yes=0;
            for(auto i:support){
                auto& row=data[i];bool event=row.observe[e]<=observed;
                auto& side=event?below:above;
                yes+=event;
                for(size_t a=0;a<actions;a++)side[a]+=row.future[a];
            }
            if(!yes||yes==support.size())continue;
            double future=(*std::min_element(below.begin(),below.end())+
                           *std::min_element(above.begin(),above.end()))/n;
            double info=std::max(0.,best-future);
            double gain=(remaining-1)*info-premium;
            if(gain>next.gain)next={e,observed,info,premium,gain};
        }
        return next;
    }
    void see(const Option& e,double wall){
        spent[e.action]=true;
        const bool event=wall<=e.threshold;
        auto end=std::remove_if(support.begin(),support.end(),[&](size_t i){
            return (data[i].observe[e.action]<=e.threshold)!=event;
        });
        support.erase(end,support.end());
        require(!support.empty(),"empty posterior");
    }
};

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
    auto opt=provisional.step(requests,spend>0);
    double base=0;
    for(auto& row:rows)base+=row.future[cold];
    base/=rows.size();
    double fee=lookup+elapsed(begin);
    double gross=std::max(0.,(base-provisional.best)*requests)+opt.gain;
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
