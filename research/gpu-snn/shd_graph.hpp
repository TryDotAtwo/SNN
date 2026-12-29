// Injected in the host translation unit after the archived shape and CUDA checks.
// Two incidence vertices per ROI replace each complete sum/broadcast. They do
// not count towards any cell total. A portal adaptation has its own input
// to the same recipients. This is a support graph, not a Jacobian.
struct StudyProjection {
    int n;
    std::vector<int> first, sources;
    template<class Edges>
    StudyProjection(int size, bool reverse, Edges& edges) : n(size), first(n+1) {
        edges([&](int a,int b){++first[1+(reverse?b:a)];});
        for(int j=0;j<n;j++)first[j+1]+=first[j];
        sources.resize(first.back());
        auto pos=first;
        edges([&](int a,int b){sources[pos[reverse?b:a]++]=reverse?a:b;});
    }
    std::vector<char> reach(const std::vector<int>& start) const {
        auto q=start;
        std::vector<char> seen(n);
        for(int i:q)seen[i]=1;
        for(size_t i=0;i<q.size();++i)
            for(int j=first[q[i]];j<first[q[i]+1];++j) {
                int v=sources[j];
                if(!seen[v]){seen[v]=1;q.push_back(v);}
            }
        return seen;
    }
    std::vector<int> exit_order() const {
        std::vector<int> stack,order,pos=first;
        std::vector<char> seen(n);
        for(int root=0;root<n;++root)if(!seen[root]){
            stack.push_back(root);seen[root]=1;
            while(!stack.empty()){
                int i=stack.back();
                if(pos[i]==first[i+1]){order.push_back(i);stack.pop_back();continue;}
                int v=sources[pos[i]++];
                if(!seen[v]){stack.push_back(v);seen[v]=1;}
            }
        }
        return order;
    }
};

static const float *study_weights_ptr,*study_inputs_ptr;
static float *study_head_ptr;
static full_shd::RegionDynamics study_dyn;

static void export_active_graph(const unsigned char* activity) {
    constexpr int N=shape::neurons, R=shape::regions_count;
    auto get=[](const float* src,int n){
        std::vector<float> x(n);
        CUDA_CHECK(cudaMemcpy(x.data(),src,n*sizeof(float),cudaMemcpyDeviceToHost));
        return x;
    };
    const auto G=shape::make_graph();
    const auto W=get(study_weights_ptr,shape::parameters);
    const auto H=get(study_head_ptr,readout_parameters);
    const auto gain=get(study_dyn.incoming_gain,R),strength=get(study_dyn.adapt_strength,R),
               decay=get(study_dyn.adapt_decay,R),input=get(study_inputs_ptr,bands);
    auto half_value=[](float x){return __half2float(__float2half_rn(x));};
    auto tensor=[](int t){return t%shape::cells_per_warp<shape::tensor_cells;};
    const bool split=std::getenv("STUDY_SPLIT")!=nullptr;
    // The participation audit is for the uncut checkpoint. Verify coverage
    // of the actual encoded plan separately before collapsing incidences.
    if (!std::getenv("SNN_RETAIN") || std::stoi(std::getenv("SNN_RETAIN"))!=31)
        throw std::runtime_error("expected uncut routes for graph audit");
    std::vector<char> driven(R),nonzero(R);
    for(int i=0;i<bands;i++) driven[i*R/bands]=half_value(input[i]*std::log(256.f))!=0.f;
    for(int j=0;j<classes*readout_width;++j) nonzero[j%R]|=H[j]!=0;
    for(int mode=0;mode<=(activity?2:0);++mode){
        auto keep=[&](int i){return !mode || activity[i]>=mode;};
        int cells=0,nt=0,portal=0,local=0,routes=0,adapt=0;
        std::vector<int> pubs(R),dst(R),in,out;
        for(int i=0;i<N;++i)if(keep(i)){
            const int r=G.neuron_roi[i];
            ++cells;nt+=tensor(i);
            if(driven[r]&&(!split||tensor(i)))in.push_back(i);
            if(nonzero[r]&&(!split||tensor(i)))out.push_back(i);
            if(!split||!tensor(i))++dst[r];
        }
        shape::for_each_local_edge(G,[&](int u,int v,int p){
            local+=keep(u)&&keep(v)&&half_value(W[p])!=0.f;
        });
        for(int r=0;r<R;r++)for(int l=0;l<shape::portal_lanes;l++)
            if(keep(G.regions[r].portal_cell+l)){pubs[r]++;portal++;}
        long long contacts=0,feedback=0;
        auto adapting=[&](int r){return half_value(strength[r])!=0.f&&half_value(decay[r])!=1.f;};
        for(int r=0;r<R;r++){
            if(adapting(r)&&pubs[r]&&dst[r]){feedback+=pubs[r]*dst[r];++adapt;}
            if(half_value(gain[r])!=0.f&&dst[r])for(int j=G.roi_offsets[r];j<G.roi_offsets[r+1];j++){
                contacts+=pubs[G.roi_sources[j]]*dst[r];
                routes+=pubs[G.roi_sources[j]]!=0;
            }
        }
        auto enumerate=[&](auto add){
            shape::for_each_local_edge(G,[&](int u,int v,int p){
                if(keep(u)&&keep(v)&&half_value(W[p])!=0.f)add(u,v);
            });
            for(int r=0;r<R;r++){
                for(int l=0;l<shape::portal_lanes;l++){
                    int i=G.regions[r].portal_cell+l;
                    if(keep(i))add(i,N+r);
                }
                if(adapting(r))add(N+r,N+R+r);
                if(half_value(gain[r])!=0.f)
                    for(int j=G.roi_offsets[r];j<G.roi_offsets[r+1];j++)add(N+G.roi_sources[j],N+R+r);
            }
            for(int i=0;i<N;++i)if(keep(i)&&(!split||!tensor(i)))add(N+R+G.neuron_roi[i],i);
        };
        StudyProjection f(N+2*R,false,enumerate),b(N+2*R,true,enumerate);
        auto a=f.reach(in),z=b.reach(out);
        int from=0,to=0,both=0;
        for(int i=0;i<N;i++){from+=a[i];to+=z[i];both+=a[i]&&z[i];}
        auto order=f.exit_order();
        std::vector<int> q;
        std::vector<char> seen(N+2*R);
        int comps=0,largest=0,lt=0,lio=0;
        for(auto it=order.rbegin();it!=order.rend();++it)if(!seen[*it]){
            q.clear();q.push_back(*it);seen[*it]=1;
            int k=0,kt=0,kio=0;
            for(size_t i=0;i<q.size();i++){
                int u=q[i];
                if(u<N&&keep(u)){++k;kt+=tensor(u);kio+=a[u]&&z[u];}
                for(int j=b.first[u];j<b.first[u+1];j++){
                    int v=b.sources[j];
                    if(!seen[v]){q.push_back(v);seen[v]=1;}
                }
            }
            comps+=k>0;
            if(k>largest){largest=k;lt=kt;lio=kio;}
        }
        std::printf("GRAPH,%s,%d,%d,%d,%d,%d,%lld,%d,%lld,%d,%d,%d,%d,%d,%d,%d\n",
            mode==0?"support":mode==1?"fired":"varied",cells,nt,portal,local,routes,contacts,
            adapt,feedback,from,to,both,comps,largest,lt,lio);
    }
}
