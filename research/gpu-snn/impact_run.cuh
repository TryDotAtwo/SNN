// SPDX-License-Identifier: Apache-2.0
// Included within namespace study of the existing model/route adapter.
using perturb::Tape;
using perturb::L;
constexpr int tensor_bits=4*tiles;
constexpr L tensor_mask=(1ull<<tensor_bits)-1;
struct CellDiff { U n_t,n_c,x_t,x_c,before,after,end,early; };
struct PortalDiff { U first,last,n,absolute,early; };

// One bit per cell in the two population fragments belonging to this lane.
__global__ void cells_changed(const L* a,const L* b,L* seen,CellDiff* result,U stride,U ticks,U earliest){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=stride)return;
    L any=0,last=0;
    U xt=0,xc=0,p=0,q=0,early=0;
    for(U t=0;t<ticks;t++){
        size_t j=size_t(t)*stride+i;
        L x=a[j],y=b[j];
        last=x^y;
        any|=last;
        early|=t<earliest&&last;
        xt+=__popcll(last&tensor_mask);
        xc+=__popcll(last&~tensor_mask);
        p+=__popcll(x);q+=__popcll(y);
    }
    if(seen)seen[i]|=any;
    auto sum=[](U x){return __reduce_add_sync(0xffffffffu,x);};
    CellDiff d={sum(__popcll(any&tensor_mask)),sum(__popcll(any&~tensor_mask)),
                sum(xt),sum(xc),sum(p),sum(q),sum(__popcll(last)),sum(early)};
    if(!(i%32))result[i/32]=d;
}

__global__ void messages_changed(const U* a,const U* b,PortalDiff* result,U n,U ticks,U generation){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    PortalDiff d={};
    for(U t=0;t<ticks;t++){
        size_t j=size_t(t)*n+i;
        U x=a[j],y=b[j];
        d.early|=t<=generation && x!=y;
        int delta=__popc(x)-__popc(y);
        if(delta){
            if(!d.first)d.first=t;
            d.last=t;
            ++d.n;d.absolute+=abs(delta);
        }
    }
    result[i]=d;
}

template<class T>void send_data(T* dst,const vector<T>& v){
    CUDA(cudaMemcpy(dst,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T>void receive_data(vector<T>& v,const T* src){
    CUDA(cudaMemcpy(v.data(),src,v.size()*sizeof(T),cudaMemcpyDeviceToHost));
}

struct Shape {
    const void* fn;
    int blocks=0,width=0;
    size_t bytes=0;
    Shape(const void* f,int count,const char* name):fn(f){
        // No timing contest. Minimize the maximum assigned warps per SM for
        // a balanced mapping, then block count. Admission uses actual occupancy.
        const auto& d=runner().device;
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr,f));
        auto best=std::make_tuple(INT_MAX,INT_MAX,INT_MAX);
        for(int w=1; w<=std::min(d.maxThreadsPerBlock,attr.maxThreadsPerBlock)/32; ++w){
            size_t sh=size_t(2)*tiles*w*32*sizeof(U);
            if(attr.sharedSizeBytes+sh>d.sharedMemPerBlock)continue;
            int active=0;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,f,32*w,sh));
            int grid=(count+w-1)/w,sm=d.multiProcessorCount;
            if(!d.cooperativeLaunch||grid>active*sm)continue;
            auto key=std::make_tuple(((grid+sm-1)/sm)*w,grid,w);
            if(key<best){best=key;blocks=grid;width=w;bytes=sh;}
        }
        logrow("ADMISSION",name,blocks,width,bytes,attr.numRegs,attr.localSizeBytes);
    }
};

struct Trace {
    DeviceBuffer<L> raster;
    DeviceBuffer<U> pub;
    Trace(size_t lanes,size_t n,U t):raster(lanes*t),pub(n*t){}
};

vector<U> distances(const vector<vector<U>>& to,U s){
    // Leave d[s] unset until a positive length path returns to s.
    vector<U> d(to.size(),UINT_MAX),queue;
    for(U v:to[s])if(d[v]==UINT_MAX){d[v]=1;queue.push_back(v);}
    for(size_t i=0;i<queue.size();++i){
        U u=queue[i];
        for(U v:to[u])if(d[v]==UINT_MAX){d[v]=d[u]+1;queue.push_back(v);}
    }
    return d;
}

int run(int argc,char** argv){
    require(argc==4,"impact TICKS SEED OUTPUT_PREFIX (SNN_SHEETS controls graph size)");
    U ticks=natural(argv[1]),seed=natural(argv[2]);
    string prefix(argv[3]);
    require(ticks>=2&&A(ticks)*cells<=UINT32_MAX,"need publication and 32-bit per-warp sums");
    Model m(true);
    require(m.packed,"diagnostic requires packed regional routes");
    int k=m.sheets;
    U n=m.regions,w=warps*k,stride=w*32;
    const auto& device=runner().device;
    logrow("DEVICE",device.name,device.multiProcessorCount);
    logrow("INPUT",ticks,seed,k,w,n,m.neurons);
    Shape sync(sync_fn(),w,"reference"),diag(impact_fn(),w,"record");
    if(!sync.width||!diag.width){logrow("NO_RESIDENCY",k);return 0;}
    U threads=32; // One complete warp, no partial reductions.
    auto host=generate_weights(w,seed);
    DeviceBuffer<float> weights(host.size()),voltage(m.neurons);
    DeviceBuffer<U> plan(m.clock_plan.size()),boxes(2*size_t(n)),spikes(m.neurons);
    DeviceBuffer<Tape> tape(1);
    send_data(weights.data,host);
    send_data(plan.data,m.clock_plan);
    Trace base(stride,n,ticks),live(stride,n,ticks),held(stride,n,ticks);
    DeviceBuffer<CellDiff> device_cells(w);
    DeviceBuffer<PortalDiff> device_portals(n);
    DeviceBuffer<L> seen(5*size_t(stride));
    CUDA(cudaMemset(seen.data,0,5*size_t(stride)*sizeof(L)));
    vector<CellDiff> by_warp(w);
    vector<PortalDiff> by_port(n);
    vector<vector<U>> to(n);
    for(U r=0;r<n;r++)for(U s:m.rows[r])to[s].push_back(r);

    auto launch=[&](const Shape& sched,Trace& z,U s,U g,U control){
        Tape h={base.raster.data,z.raster.data,z.pub.data,s,g,control,0};
        CUDA(cudaMemcpy(tape.data,&h,sizeof h,cudaMemcpyHostToDevice));
        CUDA(cudaMemset(boxes.data,0,2*size_t(n)*sizeof(U)));
        U* unused=nullptr;
        void* args[]={&weights.data,&plan.data,&boxes.data,&voltage.data,&spikes.data,&ticks,&k,&tape.data,&unused};
        CUDA(cudaLaunchCooperativeKernel(sched.fn,sched.blocks,sched.width*32,args,sched.bytes,nullptr));
        CUDA(cudaMemcpy(&h,tape.data,sizeof h,cudaMemcpyDeviceToHost));
        require(h.edits==U(s<n),"edit count");
    };
    auto difference=[&](Trace& a,Trace& b,U g,int mode){
        L* dest=mode<0?nullptr:seen.data+size_t(mode)*stride;
        cells_changed<<<stride/threads,threads>>>(a.raster.data,b.raster.data,dest,device_cells.data,stride,ticks,g);
        messages_changed<<<(n+threads-1)/threads,threads>>>(a.pub.data,b.pub.data,device_portals.data,n,ticks,g);
        CUDA(cudaGetLastError());
        receive_data(by_warp,device_cells.data);
        receive_data(by_port,device_portals.data);
    };
    Last original,recorded;
    launch(sync,base,UINT_MAX,ticks,0);original.capture(voltage.data,spikes.data,m.neurons);
    launch(diag,base,UINT_MAX,ticks,0);recorded.capture(voltage.data,spikes.data,m.neurons);
    recorded.compare(original,"recorded",true);
    launch(diag,held,UINT_MAX,ticks,3);
    difference(base,held,ticks,-1);
    A emitted=0;
    for(auto d:by_warp){require(!d.early,"replay changed spikes");emitted+=d.before;}
    for(auto d:by_port)require(!d.early,"replay changed publication");
    logrow("REPLAY",emitted,0,0);

    vector<L> raster(size_t(stride)*ticks);
    vector<U> pub(size_t(n)*ticks),first(n,ticks);
    receive_data(raster,base.raster.data);receive_data(pub,base.pub.data);
    U eligible=0;
    A published=0;
    for(U r=0;r<n;r++){
        U owner=warps*(r/nr)+m.g.warp[r%nr];
        const auto* p=m.clock_plan.data()+size_t(owner)*plan_stride;
        U shift=tensor_bits+2*(pairs/(p[0]&255u))*(r-p[1]);
        require(shift<64,"raster index");
        for(U t=0;t<ticks;t++){
            U mask=0,x=pub[size_t(t)*n+r];
            if(t)for(int lane=0;lane<portal_lanes;lane++)
                mask|=U((raster[size_t(t-1)*stride+32*owner+lane]>>shift)&1)<<lane;
            require(x==mask,"portal raster disagrees with outgoing word");
            published+=__builtin_popcount(x);
            if(x&&first[r]==ticks){first[r]=t;++eligible;}
        }
    }
    logrow("BASE",n,eligible,published);
    std::ofstream out(prefix+".csv"),matrix(prefix+"-first.csv");
    out<<"source,generation,mask_size,mode,tensor,cuda,tensor_xor,cuda_xor,base,variant,end_xor,"
          "reached,nonneighbor,other_sheet,return_tick,first,last,max_distance,min_slack,tight,changed_words,abs_count\n";
    matrix<<"source,mode";
    for(U r=0;r<n;r++)matrix<<','<<r;
    matrix<<'\n';
    A checked=0;
    for(U s=0;s<n;s++){
        U g=first[s];
        if(g==ticks){
            out<<s<<",-1,0,-1";
            for(int j=0;j<18;j++)out<<",0";
            out<<'\n';
            continue;
        }
        auto d=distances(to,s);
        auto report=[&](Trace& a,Trace& b,int mode,U extra){
            difference(a,b,g,mode);
            A nt=0,nc=0,xt=0,xc=0,p=0,q=0,last=0;
            for(auto z:by_warp){
                require(!z.early,"spike difference before intervention");
                nt+=z.n_t;nc+=z.n_c;xt+=z.x_t;xc+=z.x_c;p+=z.before;q+=z.after;last+=z.end;
            }
            U reached=0,beyond=0,cross=0,lo=ticks,hi=0,far=0,slack=ticks,tight=0;
            A count=0,absolute=0;
            matrix<<s<<','<<mode;
            for(U r=0;r<n;r++){
                auto z=by_port[r];
                require(!z.early,"publication changed too early");
                matrix<<','<<z.first;
                if(!z.first)continue;
                require(d[r]!=UINT_MAX&&A(z.first)>=A(g)+d[r]+extra,"causal cone violated");
                ++checked;
                ++reached;beyond+=r!=s&&d[r]>1;cross+=r/nr!=s/nr;
                lo=std::min(lo,z.first);hi=std::max(hi,z.last);far=std::max(far,d[r]);
                U delay=z.first-g-d[r]-extra;
                slack=std::min(slack,delay);tight+=delay==0;
                count+=z.n;absolute+=z.absolute;
            }
            matrix<<'\n';
            out<<s<<','<<g<<','<<__builtin_popcount(pub[size_t(g)*n+s])<<','<<mode
               <<','<<nt<<','<<nc<<','<<xt<<','<<xc<<','<<p<<','<<q<<','<<last
               <<','<<reached<<','<<beyond<<','<<cross<<','<<by_port[s].first
               <<','<<(hi?lo:0)<<','<<hi<<','<<far<<','<<(hi?int(slack):-1)<<','<<tight
               <<','<<count<<','<<absolute<<'\n';
        };
        launch(diag,live,s,g,0);
        report(base,live,0,0);
        for(int side:{1,2}){
            launch(diag,held,s,g,side);
            report(base,held,side,0);
            report(live,held,side+2,side);
        }
    }
    matrix.close();out.close();require(matrix.good()&&out.good(),"output failure");
    vector<L> united(5*size_t(stride));
    receive_data(united,seen.data);
    for(int j=0;j<5;j++){
        A a=0,b=0;
        for(U i=0;i<stride;i++){
            auto x=united[size_t(j)*stride+i];
            a+=__builtin_popcountll(x&tensor_mask);b+=__builtin_popcountll(x&~tensor_mask);
        }
        logrow("UNION",j,a,b,a+b);
    }
    logrow("COMPLETE",k,n,eligible,checked);
    return 0;
}
