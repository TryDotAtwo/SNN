// Before activating additional contexts, reuse matched, end-to-end
// measurements of this physical split against the actual local alternative.
// A record is one paired experiment, not one hypothetical independent
// measurement of startup per repeat.
#pragma once
struct Admission {
    string path,key,caps,layout;
    int n=0,choice=-1;
    double fee=0,activation=0;
    bool collect=false;
    static string limits(int count) {
        void* lib=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL);
        if(!lib)return "";
        auto init=(int(*)())dlsym(lib,"nvmlInit_v2");
        auto done=(int(*)())dlsym(lib,"nvmlShutdown");
        auto get=(int(*)(const char*,void**))dlsym(lib,"nvmlDeviceGetHandleByPciBusId_v2");
        auto limit=(int(*)(void*,unsigned*))dlsym(lib,"nvmlDeviceGetEnforcedPowerLimit");
        std::ostringstream out;
        if(init&&done&&get&&limit&&init()==0){
            for(int i=0;i<count;++i){
                void* h=nullptr;char id[64]={};unsigned watts=0;
                if(cudaDeviceGetPCIBusId(id,sizeof(id),i)!=cudaSuccess||
                   get(id,&h)||limit(h,&watts)||!watts){out.str("");break;}
                out<<watts<<'.';
            }
            done();
        }
        dlclose(lib);
        return out.str();
    }
    string context(const Bench& b,const vector<Trial>& local,U duration)const{
        std::ostringstream x;
        x<<signature(b,local,duration,0)<<"group-v1/"<<n;
        for(int i=0;i<n;++i){
            cudaDeviceProp d{};
            node::checked(cudaGetDeviceProperties(&d,i));
            x<<'/'<<d.major<<'.'<<d.minor<<'/'<<d.multiProcessorCount<<'/'<<d.regsPerMultiprocessor
             <<'/'<<d.warpSize<<'/'<<d.l2CacheSize<<'/'<<d.memoryBusWidth<<'/'<<d.memoryClockRate
             <<'/'<<d.clockRate<<'/'<<d.sharedMemPerMultiprocessor<<'/'<<d.totalGlobalMem;
            for(int j=0;j<n;++j)if(i!=j){
                int ok=0,atomic=0,distance=0;
                node::checked(cudaDeviceCanAccessPeer(&ok,i,j));
                if(ok){
                    node::checked(cudaDeviceGetP2PAttribute(&atomic,cudaDevP2PAttrNativeAtomicSupported,i,j));
                    node::checked(cudaDeviceGetP2PAttribute(&distance,cudaDevP2PAttrPerformanceRank,i,j));
                }
                x<<'/'<<ok<<'.'<<atomic<<'.'<<distance;
            }
        }
        return x.str();
    }

    void begin(const string& table,const Bench& b,const vector<Trial>& local,
               U duration,U requests,bool experiment){
        node::checked(cudaGetDeviceCount(&n));
        if(n<2||local.empty())return;
        path=table+".activation."+std::to_string(duration);
        collect=experiment;
        if(collect){
            auto start=StudyClock::now();
            key=context(b,local,duration);
            caps=limits(n);
            fee=elapsed(start);
            return;
        }
        auto then=StudyClock::now();
        std::ifstream input(path);
        if(!input)return;
        if(!std::getline(input,key)||!std::getline(input,caps)||caps.empty()||
           !std::getline(input,layout)||layout.empty())return;
        int prior=-1;
        string line;
        double gain=0,low=INFINITY,high=-INFINITY,query=0;
        size_t size=0;
        while(std::getline(input,line)){
            int fallback;
            double extra,cost,single,group;string rest;
            std::istringstream record(line);
            if(!(record>>fallback>>extra>>cost>>single>>group)||(record>>rest)||
               (fallback!=1&&fallback!=0)||(prior!=-1&&prior!=fallback)||
               !(extra>0&&cost>0&&single>0&&group>0&&std::isfinite(extra+cost+single+group)))return;
            prior=fallback;
            double saving=requests*(single-group)-extra;
            gain+=saving;query+=cost;++size;
            low=std::min(low,saving);high=std::max(high,saving);
        }
        if(!input.eof()||!size)return;
        gain/=size;
        query=query/size+elapsed(then);
        const int proposed=gain>0;
        const double improvement=proposed==prior?0:std::abs(gain);
        logrow("ADMISSION",size,requests,prior,gain,low,high,query,improvement,
               improvement>0?query/improvement:INFINITY);
        // Without an arm change the matched record cannot justify a
        // readiness query. The reported boundary is conditional on context
        // persistence. Never infer compatibility from an accelerator name.
        if(improvement<=query)return;
        auto start=StudyClock::now();
        if(context(b,local,duration)!=key){
            logrow("ADMISSION_MISS","model_or_device");return;
        }
        if(limits(n)!=caps){
            logrow("ADMISSION_MISS","power");return;
        }
        choice=proposed;
        logrow("ADMIT",choice,elapsed(start));
    }

    void record(const Trial& group,bool fallback,const vector<double>& local,
                const vector<double>& other){
        if(!collect||!group.linked||!group.linked->identity_valid||caps.empty()||key.empty())return;
        std::ifstream previous(path);
        bool append=bool(previous);
        string a,c,d;
        if(append&&(!std::getline(previous,a)||a!=key||!std::getline(previous,c)||c!=caps||
                     !std::getline(previous,d)||d!=group.linked->identity)){
            logrow("ADMISSION_INCOMPATIBLE","preserved_previous");return;
        }
        previous.close();
        std::ofstream out(path,std::ios::app);
        if(!append)out<<key<<'\n'<<caps<<'\n'<<group.linked->identity<<'\n';
        double s=std::accumulate(local.begin(),local.end(),0.)/local.size();
        double m=std::accumulate(other.begin(),other.end(),0.)/other.size();
        out<<std::setprecision(17)<<int(fallback)<<' '<<activation<<' '<<fee<<' '<<s<<' '<<m<<'\n';
        out.flush();require(bool(out),"saving activation price");
        logrow("ADMISSION_ROW",int(fallback),activation,fee,s,m);
    }
};
