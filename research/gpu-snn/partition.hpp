// One process, one CUDA host, a common clock. Scheduling optimizes a
// zero-reordering representation: one consecutive span of whole warps per
// participating device. No model names, fixed sheet counts or size cutoffs.
#pragma once
namespace node {
inline void checked(cudaError_t x){
    if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));
}
struct Restore {
    int dev=0;
    Restore(){checked(cudaGetDevice(&dev));}
    ~Restore(){cudaSetDevice(dev);}
};
struct Width {
    int w,blocks_sm,capacity;
    size_t shared;
};
struct Device {
    int id,sm,regs,local,capacity=0;
    size_t free,total,base,per;
    string signature;
    vector<Width> shapes;
    int busy(int count,Width a)const{return ((count+a.w*sm-1)/(a.w*sm))*a.w;}
    Width shape(int count)const{
        Width best{};
        auto cost=[&](Width a){return std::make_tuple(busy(count,a),(count+a.w-1)/a.w,a.shared);};
        for(auto a:shapes)if(a.capacity>=count&&(!best.w||cost(a)<cost(best)))best=a;
        require(best.w!=0,"insufficient residency");
        return best;
    }
};
struct NodeMap {
    const Model& m;
    int n;
    const void *fn;
    vector<Device> gpu;
    vector<vector<int>> peer,native,distance;
    vector<int> first,owner;
    vector<vector<int>> demands;
    NodeMap(const Model& model,int count,const void* f):m(model),n(warps*model.sheets),fn(f),
         first(n+1),owner(model.regions),demands(model.regions){
        Restore s;
        for(int i=0;i<count;++i){
            if(cudaSetDevice(i)!=cudaSuccess){cudaGetLastError();continue;}
            cudaDeviceProp d{};
            checked(cudaGetDeviceProperties(&d,i));
            if(!d.cooperativeLaunch||!d.canMapHostMemory||!d.unifiedAddressing||d.warpSize!=32)continue;
            cudaFuncAttributes a{};
            if(cudaFuncGetAttributes(&a,f)!=cudaSuccess){cudaGetLastError();continue;}
            Device h{};
            h.id=i;h.sm=d.multiProcessorCount;h.regs=a.numRegs;h.local=a.localSizeBytes;
            checked(cudaMemGetInfo(&h.free,&h.total));
            h.base=sizeof(Wire)+sizeof(U)+sizeof(U)*(3*size_t(m.regions)+1)+sizeof(U*)*m.regions;
            if(!m.packed)h.base+=sizeof(U)*m.incoming.size();
            h.per=sizeof(U)*(size_t(weight_stride)+2*cells+plan_stride);
            auto room=h.free>h.base?(h.free-h.base)/h.per:0;
            std::ostringstream key;
            key<<d.major<<'.'<<d.minor<<'/'<<h.sm<<'/'<<h.regs<<'/'<<h.local<<'/'<<h.total
               <<'/'<<d.l2CacheSize<<'/'<<d.memoryBusWidth<<'/'<<d.memoryClockRate<<'/'<<d.clockRate;
            for(int w=1;w<=std::min(d.maxThreadsPerBlock,a.maxThreadsPerBlock)/d.warpSize;++w){
                size_t shared=2*tiles*d.warpSize*w*sizeof(U);
                int c=0;checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&c,f,w*d.warpSize,shared));
                if(c<=0)continue;
                int capacity=int(std::min(size_t(w)*c*h.sm,room));
                h.shapes.push_back({w,c,capacity,shared});
                h.capacity=std::max(h.capacity,capacity);
                key<<'.'<<w<<'x'<<c;
            }
            logrow("NODE",i,h.sm,h.regs,h.local,h.capacity,h.free,h.base,h.per);
            h.signature=key.str();
            if(h.capacity)gpu.push_back(h);
        }
        int g=gpu.size();
        peer=native=distance=vector<vector<int>>(g,vector<int>(g));
        for(int i=0;i<g;++i)for(int j=0;j<g;++j)if(i!=j){
            auto a=gpu[i].id,b=gpu[j].id;
            checked(cudaDeviceCanAccessPeer(&peer[i][j],a,b));
            if(peer[i][j]){
                checked(cudaDeviceGetP2PAttribute(&native[i][j],cudaDevP2PAttrNativeAtomicSupported,a,b));
                checked(cudaDeviceGetP2PAttribute(&distance[i][j],cudaDevP2PAttrPerformanceRank,a,b));
            }
            logrow("CHANNEL",a,b,peer[i][j],native[i][j],distance[i][j]);
        }
        for(int w=0;w<n;++w)first[w]=(w/warps)*nr+m.g.warp_roi_start[w%warps];
        first[n]=m.regions;
        for(int w=0;w<n;++w)for(int id=first[w];id<first[w+1];++id){
            owner[id]=w;
            for(int source:m.rows[id])demands[source].push_back(w);
        }
        for(auto& v:demands)v.erase(std::unique(v.begin(),v.end()),v.end());
    }

    // Number of outside source masks required by [lo,j). A source becomes
    // external only once, then ceases to be external if we absorb its owner.
    vector<int> incoming(int lo,int end)const{
        vector<int> cost(end-lo+1);
        vector<unsigned char> seen(m.regions);
        int needed=0;
        for(int w=lo;w<end;w++){
            for(int r=first[w];r<first[w+1];++r)needed-=seen[r];
            for(int r=first[w];r<first[w+1];++r)for(int source:m.rows[r])
                if(!seen[source]){
                    seen[source]=1;
                    needed+=owner[source]<lo||owner[source]>w;
                }
            cost[w+1-lo]=needed;
        }
        return cost;
    }
    struct Split {
        A flow=UINT64_MAX;
        int busy=INT_MAX;
        vector<int> end;
    };
    // The capacity vector defines a multiset, not a 32/64-bit device mask.
    // Equal occupancy and capacity profiles are interchangeable at this
    // stage. The later physical assignment restores the actual peer graph.
    Split partition()const{
        // A source contributes to [a,n) exactly on the interval
        // owner(source) < a <= last_target(source). Accumulate through a
        // difference array, avoiding an entire sweep at every last rank.
        vector<int> suffix(n+1);
        for(U s=0;s<m.regions;s++)if(!demands[s].empty()){
            int end=demands[s].back();
            if(end>owner[s]){++suffix[owner[s]+1];--suffix[end+1];}
        }
        std::partial_sum(suffix.begin(),suffix.end(),suffix.begin());
        std::map<std::pair<int,vector<int>>,Split> memo;
        std::function<Split(int,vector<int>)> solve;
        solve=[&](int lo,vector<int> rem)->Split{
            if(lo==n)return Split{0,0,{}};
            auto key=std::make_pair(lo,rem);
            auto found=memo.find(key);if(found!=memo.end())return found->second;
            int cap=0,largest=0;
            for(int i:rem){cap+=gpu[i].capacity;largest=std::max(largest,gpu[i].capacity);}
            Split best;
            if(cap<n-lo)return best;
            if(rem.size()==1){
                auto& d=gpu[rem[0]];
                return lo?Split{A(suffix[lo]),d.busy(n-lo,d.shape(n-lo)),{n}}:best;
            }
            auto count=incoming(lo,std::min(n,lo+largest));
            std::set<std::tuple<string,int>> visited;
            for(size_t j=0;j<rem.size();j++){
                auto& d=gpu[rem[j]];
                if(!visited.emplace(d.signature,d.capacity).second)continue;
                vector<int> rest=rem;rest.erase(rest.begin()+j);
                int last=std::min(n,lo+d.capacity);
                if(lo==0)last=std::min(last,n-1);
                for(int next=std::max(lo+1,n-(cap-d.capacity));next<=last;next++){
                    if(A(count[next-lo])>best.flow)continue;
                    Split tail=solve(next,rest);
                    if(tail.flow==UINT64_MAX)continue;
                    int busy=std::max(tail.busy,d.busy(next-lo,d.shape(next-lo)));
                    A words=count[next-lo]+tail.flow;
                    if(std::tie(words,busy)<std::tie(best.flow,best.busy)){
                        best={words,busy,{next}};
                        best.end.insert(best.end.end(),tail.end.begin(),tail.end.end());
                    }
                }
            }
            memo.emplace(std::move(key),best);
            return best;
        };
        vector<int> all(gpu.size());std::iota(all.begin(),all.end(),0);
        return solve(0,all);
    }

    // Hardware-derived epsilon constraint for the next point of the
    // discrete Pareto frontier. All legal widths remain available.
    void restrict_busy(int ceiling){
        for(auto& d:gpu){
            int capacity=0;
            for(auto a:d.shapes)
                capacity=std::max(capacity,std::min(a.capacity,(ceiling/a.w)*a.w*d.sm));
            d.capacity=capacity;
        }
    }

    struct Layout {
        vector<int> ends,devices;
        vector<vector<int>> sends;
        vector<vector<int>> flow;
        int count=0;
        A total=0;
    };
    Layout map(const Split& parts)const{
        Layout a;
        a.ends={0};a.ends.insert(a.ends.end(),parts.end.begin(),parts.end.end());
        int k=a.count=parts.end.size();
        vector<int> rank(n);
        for(int i=0;i<k;i++)std::fill(rank.begin()+a.ends[i],rank.begin()+a.ends[i+1],i);
        a.flow.assign(k,vector<int>(k));a.sends.resize(m.regions);
        for(U src=0;src<m.regions;++src){
            int from=rank[owner[src]];
            for(int w:demands[src]){
                int to=rank[w];
                if(to==from||(!a.sends[src].empty()&&a.sends[src].back()==to))continue;
                ++a.total;++a.flow[from][to];a.sends[src].push_back(to);
            }
        }
        require(parts.flow==a.total,"partition did not preserve distinct sources");
        // After cutting, optimize which physical GPU owns each interval.
        // Keep the same capacity and busiest-SM bound. Compare mapped
        // payload, mapped control words and CUDA's ordinal link rank.
        vector<int> assign(k,-1),used(gpu.size());
        std::tuple<A,A,int> best{UINT64_MAX,UINT64_MAX,INT_MAX};
        std::function<void(int,A,A,int)> fit=[&](int x,A host,A signals,int worst){
            auto score=std::make_tuple(host,signals,worst);
            if(score>=best)return;
            if(x==k){best=score;a.devices=assign;return;}
            int len=a.ends[x+1]-a.ends[x];
            for(int i=0;i<int(gpu.size());++i)if(!used[i]&&gpu[i].capacity>=len){
                if(gpu[i].busy(len,gpu[i].shape(len))>parts.busy)continue;
                A bh=host,bs=signals;int mx=worst;
                for(int j=0;j<x;j++)if(a.flow[x][j]||a.flow[j][x]){
                    int y=assign[j];
                    if(!peer[i][y])bh+=a.flow[x][j];else if(a.flow[x][j])mx=std::max(mx,distance[i][y]);
                    if(!peer[y][i])bh+=a.flow[j][x];else if(a.flow[j][x])mx=std::max(mx,distance[y][i]);
                    bs+=!native[i][y];bs+=!native[y][i];
                }
                used[i]=1;assign[x]=i;fit(x+1,bh,bs,mx);used[i]=0;
            }
        };
        fit(0,0,0,0);
        require(int(a.devices.size())==k,"unassigned partition");
        logrow("CUT",k,n,parts.busy,a.total,std::get<0>(best),std::get<1>(best),std::get<2>(best));
        return a;
    }
};
} // namespace node
