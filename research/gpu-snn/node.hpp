#pragma once
#include "partition.hpp"
unsigned power_limit();
namespace node {
struct Portable {
    U* p=nullptr;
    explicit Portable(size_t n) {
        checked(cudaHostAlloc((void**)&p,n*sizeof(U),cudaHostAllocPortable|cudaHostAllocMapped));
        std::fill_n(p,n,0);
    }
    U* view()const{
        U* out=nullptr;checked(cudaHostGetDevicePointer(&out,p,0));
        return out;
    }
    ~Portable(){if(p)cudaFreeHost(p);}
    Portable(const Portable&)=delete;
};
struct Rank {
    int id,start,end,grid;
    Width shape;
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,finish=nullptr;
    vector<void*> allocations;
    vector<int> granted;
    float *weights=nullptr,*volt=nullptr;
    U *spike=nullptr,*plan=nullptr,*frame=nullptr,*inbox=nullptr,*wire=nullptr;
    U *common=nullptr,*mapped=nullptr;
    double duration=0;
    std::thread worker;
    std::exception_ptr error;
    Rank(int d,int first,int last,Width w):id(d),start(first),end(last),grid((last-first+w.w-1)/w.w),shape(w){}
    Rank(const Rank&)=delete;
    template<class T>T* alloc(size_t n,const T* host=nullptr) {
        if(!n)return nullptr;
        T* p=nullptr;checked(cudaMalloc(&p,n*sizeof(T)));
        allocations.push_back((void*)p);
        if(host)checked(cudaMemcpy(p,host,n*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    template<class T>T* copy(const vector<T>& v){return alloc<T>(v.size(),v.data());}
    void open(const NodeMap& nodes,const vector<float>& w,int count,Portable& mapped){
        checked(cudaSetDevice(id));common=mapped.view();
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        checked(cudaEventCreate(&begin));checked(cudaEventCreate(&finish));
        size_t len=end-start;
        weights=alloc<float>(len*weight_stride,w.data()+size_t(start)*weight_stride);
        plan=alloc<U>(len*plan_stride,nodes.m.clock_plan.data()+size_t(start)*plan_stride);
        volt=alloc<float>(len*cells);spike=alloc<U>(len*cells);
        frame=alloc<U>(size_t(2)*nodes.m.regions);inbox=alloc<U>(count);
        checked(cudaMemset(inbox,0,count*sizeof(U)));
        checked(cudaDeviceSynchronize());
        logrow("SHARD",id,start,end,shape.w,grid,shape.blocks_sm,shape.shared);
    }
    bool enable(int remote){
        auto result=cudaDeviceEnablePeerAccess(remote,0);
        if(result==cudaSuccess){granted.push_back(remote);return true;}
        cudaGetLastError();
        if(result==cudaErrorPeerAccessAlreadyEnabled)return true;
        if(result==cudaErrorPeerAccessUnsupported||result==cudaErrorTooManyPeers)return false;
        checked(result);return false;
    }
    void enqueue(const void* function,U ticks,U offset){
        U* spare=nullptr;
        void* args[]={&weights,&plan,&frame,&volt,&spike,&ticks,&offset,&wire,&spare};
        checked(cudaEventRecord(begin,stream));
        checked(cudaLaunchCooperativeKernel(function,grid,32*shape.w,args,shape.shared,stream));
        checked(cudaEventRecord(finish,stream));checked(cudaEventSynchronize(finish));
        float ms;checked(cudaEventElapsedTime(&ms,begin,finish));
        duration=double(ms)*1000;
    }
    void fetch(Last& z){
        checked(cudaSetDevice(id));size_t n=size_t(end-start)*cells;
        checked(cudaMemcpy(z.v.data()+size_t(start)*cells,volt,n*sizeof(float),cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(z.s.data()+size_t(start)*cells,spike,n*sizeof(U),cudaMemcpyDeviceToHost));
    }
    ~Rank(){
        cudaSetDevice(id);
        if(stream)cudaStreamSynchronize(stream);
        for(int r:granted)cudaDeviceDisablePeerAccess(r);
        for(auto p:allocations)cudaFree(p);
        if(begin)cudaEventDestroy(begin);
        if(finish)cudaEventDestroy(finish);
        if(stream)cudaStreamDestroy(stream);
    }
};

struct Group : Distributed {
    const Model& model;
    const void* kernel;
    std::unique_ptr<Portable> host;
    vector<std::unique_ptr<Rank>> ranks;
    int primary=0;
    std::mutex mutex;
    std::condition_variable cv;
    bool quit=false;
    size_t ready=0,done=0;
    A generation=0;
    U ticks=0;
    const size_t signals;
    // Preserve progress across runs; clear it only at a common, quiescent
    // boundary when the next 32-bit epoch range would wrap.
    U epoch=0;
    Group(const NodeMap& nd,const NodeMap::Layout& loc):model(nd.m),kernel(nd.fn),
        signals(size_t(loc.count)*loc.count){checked(cudaGetDevice(&primary));}
    void worker(Rank& r){
        try{checked(cudaSetDevice(r.id));}
        catch(...){r.error=std::current_exception();}
        std::unique_lock<std::mutex> guard(mutex);
        ++ready;cv.notify_all();
        A last=0;
        for(;;){
            cv.wait(guard,[&]{return quit||generation!=last;});
            if(quit)return;
            last=generation;U t=ticks,offset=epoch;
            guard.unlock();
            try{r.enqueue(kernel,t,offset);}
            catch(...){
                r.error=std::current_exception();
                __atomic_store_n(host->p+signals,U(1),__ATOMIC_RELEASE);
            }
            guard.lock();
            ++done;cv.notify_all();
        }
    }
    void rethrow(){
        for(auto& r:ranks)if(r->error)std::rethrow_exception(r->error);
    }
    void prepare(const NodeMap& nd,const NodeMap::Layout& loc,const vector<float>& w){
        Restore save;
        const int k=loc.count;
        const U size=model.regions;
        auto began=std::chrono::steady_clock::now();
        // One mapped block for failure and non-native system-scope flags.
        // Allocate the data mirror only if a required access cannot be enabled.
        host.reset(new Portable(signals+1));
        for(int i=0;i<k;++i){
            auto& d=nd.gpu[loc.devices[i]];
            auto width=d.shape(loc.ends[i+1]-loc.ends[i]);
            ranks.emplace_back(new Rank(d.id,loc.ends[i],loc.ends[i+1],width));
            ranks.back()->open(nd,w,k,*host);
            devices.push_back(d.id);
        }
        vector<vector<int>> direct(k,vector<int>(k)),control=direct;
        bool staged=false;
        std::ostringstream key;
        for(int i=0;i<k;i++){
            auto& r=*ranks[i];checked(cudaSetDevice(r.id));
            int a=loc.devices[i];
            key<<r.id<<'/'<<r.start<<'/'<<r.end<<'/'<<r.shape.w<<'/'<<nd.gpu[a].signature<<':';
            unsigned mw=power_limit();key<<mw<<':';
            if(!mw)identity_valid=false;
            for(int j=0;j<k;j++)if(loc.flow[i][j]||loc.flow[j][i]){
                int b=loc.devices[j];
                if(nd.peer[a][b]&&(loc.flow[i][j]||nd.native[a][b]))
                    direct[i][j]=r.enable(ranks[j]->id);
                control[i][j]=direct[i][j]&&nd.native[a][b];
                if(!direct[i][j]&&loc.flow[i][j])staged=true;
                key<<j<<'.'<<direct[i][j]<<'.'<<control[i][j]<<'.'<<nd.distance[a][b]<<'/';
                logrow("LINK",r.id,ranks[j]->id,loc.flow[i][j],direct[i][j],control[i][j]);
            }
        }
        identity=key.str();
        if(staged)mirror.reset(new Portable(size_t(2)*size));
        vector<vector<U*>> input(k,vector<U*>(size));
        for(int i=0;i<k;++i){
            auto& r=*ranks[i];checked(cudaSetDevice(r.id));
            for(U src=0;src<size;++src)input[i][src]=r.frame+src;
            if(staged)r.mapped=mirror->view();
        }
        A directs=0,mirrors=0,mapped_reads=0;
        vector<vector<U*>> copies(k);
        vector<vector<U>> start(k,vector<U>(size+1));
        for(int i=0;i<k;++i){
            auto& r=*ranks[i];
            auto& dest=copies[i];
            for(int src=nd.first[r.start];src<nd.first[r.end];++src){
                start[i][src]=U(dest.size());
                bool duplicated=false;
                for(int j:loc.sends[src]){
                    if(direct[i][j]){
                        dest.push_back(ranks[j]->frame+src);++directs;
                    }else{
                        if(!duplicated){dest.push_back(r.mapped+src);duplicated=true;++mirrors;}
                        input[j][src]=ranks[j]->mapped+src;++mapped_reads;
                    }
                }
                require(dest.size()<=UINT32_MAX,"peer offset range");start[i][src+1]=U(dest.size());
            }
        }
        require(directs+mapped_reads==loc.total,"missing destination mask");
        A wires=0;
        for(int i=0;i<k;i++){
            auto& r=*ranks[i];checked(cudaSetDevice(r.id));
            vector<LinkSignal> links;
            for(int j=0;j<k;j++)if(loc.flow[i][j]||loc.flow[j][i]){
                U* out=control[i][j]?ranks[j]->inbox+i:r.common+size_t(j)*k+i;
                U* in=control[j][i]?r.inbox+j:r.common+size_t(i)*k+j;
                links.push_back({out,in});++wires;
            }
            Wire x{size,U(r.end-r.start),U(links.size()),r.copy(links),r.common+signals,
                r.alloc<U>(1),r.copy(input[i]),r.copy(copies[i]),r.copy(start[i]),
                model.packed?nullptr:r.copy(model.incoming)};
            r.wire=reinterpret_cast<U*>(r.alloc<Wire>(1,&x));
            checked(cudaDeviceSynchronize());
        }
        // All source-to-target pointers, lists, streams and code are live
        // before any worker can submit a kernel. A single CPU process owns
        // all ranks, avoiding separate configuration/collective branches.
        for(auto& r:ranks)r->worker=std::thread(&Group::worker,this,std::ref(*r));
        std::unique_lock<std::mutex> guard(mutex);
        cv.wait(guard,[&]{return ready==ranks.size();});
        rethrow();
        extra=(directs+mirrors)*(1+sizeof(U*)/sizeof(U))+2*wires;
        setup=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-began).count();
        logrow("WIRES",directs,mirrors,mapped_reads,wires,setup);
    }
    std::unique_ptr<Portable> mirror;
    double run(U total,Last* z)override{
        Restore save;
        if(UINT32_MAX-epoch<total){
            std::fill_n(host->p,signals,U(0));
            for(auto& p:ranks){
                checked(cudaSetDevice(p->id));checked(cudaMemset(p->inbox,0,ranks.size()*sizeof(U)));
                checked(cudaDeviceSynchronize());
            }
            epoch=0;
        }
        std::unique_lock<std::mutex> guard(mutex);
        ticks=total;done=0;++generation;cv.notify_all();
        cv.wait(guard,[&]{return done==ranks.size();});
        rethrow();
        epoch+=total;
        double maximum=0;
        for(auto& p:ranks)maximum=std::max(maximum,p->duration);
        if(z)capture(*z);
        return maximum;
    }
    void capture(Last& z)override{
        Restore save;
        z.s.resize(model.neurons);z.v.resize(model.neurons);
        for(auto& p:ranks)p->fetch(z);
    }
    ~Group(){
        {
            std::lock_guard<std::mutex> guard(mutex);quit=true;cv.notify_all();
        }
        for(auto& p:ranks)if(p->worker.joinable())p->worker.join();
        for(auto& p:ranks)if(p->stream){
            cudaSetDevice(p->id);cudaStreamSynchronize(p->stream);
        }
        ranks.clear();cudaSetDevice(primary);
    }
};
} // namespace node

namespace node {
void extend(Bench& b,vector<Trial>& all,bool compare,bool frontier=false,size_t limit=SIZE_MAX,
            vector<double>* prices=nullptr){
    auto opened=std::chrono::steady_clock::now();
    size_t used=0;
    if(limit==0)return;
    int count=0;checked(cudaGetDeviceCount(&count));
    if(count<2)return;
    // For the traffic-only cold objective, the same local representation
    // on one resident GPU strictly dominates the additional pointers and
    // communication. A requested comparison or matching history must still
    // admit the distributed implementation before timing-based selection.
    auto equivalent=b.m.packed?"sync":"gather";
    for(auto& t:all)if(t.name==equivalent&&!compare){
        logrow("LOCAL_RESIDENT",count,t.name);
        return;
    }
    Restore save;
    auto fn=b.m.packed?mesh_fn():meshpull_fn();
    auto then=std::chrono::steady_clock::now();
    NodeMap nd(b.m,count,fn);
    if(nd.gpu.size()<2){logrow("NO_COHORT",nd.gpu.size());return;}
    for(;;){
        auto split=nd.partition();
        if(split.flow==UINT64_MAX){
            if(all.empty()||!all.back().linked)logrow("NO_RESIDENT_SPLIT",nd.n);
            return;
        }
        auto layout=nd.map(split);
        auto solver=std::make_shared<Group>(nd,layout);
        double planner=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-then).count();
        logrow("PLACEMENT_US",planner);
        logrow("OBJECTIVE",split.flow,split.busy);
        try{
            solver->prepare(nd,layout,b.hostw);
        }catch(const std::runtime_error& e){
            // No grid has been submitted. Preserve a viable one-GPU fallback
            // on a resource failure. Never retry after an in-flight error.
            logrow("COHORT_UNAVAILABLE",e.what());
            cudaGetLastError();
            return;
        }
        int peak=0,ctas=0;size_t sh=0;
        for(auto& p:solver->ranks){
            peak=std::max(peak,p->shape.w);ctas+=p->grid;sh=std::max(sh,p->shape.shared);
        }
        Trial next(b.m.packed?"mesh":"meshpull",fn,peak,ctas,b.m.sheets,sh);
        next.linked=solver;next.describe();all.push_back(std::move(next));
        // Minimize distinct transfers under a successively stricter bound
        // on peak work. A missed point with at least this much work and at
        // least as many transfers is dominated in the two stated objectives.
        if(prices)prices->push_back(std::chrono::duration<double,std::micro>(
                std::chrono::steady_clock::now()-opened).count());
        if(++used==limit||!frontier||split.busy<=1)return;
        nd.restrict_busy(split.busy-1);
        then=std::chrono::steady_clock::now();
    }
}
}
