// Include the historical host in one translation unit to inspect its outputs.
// Compile the original relay separately using the supplied input's build flags.
#include "region_snn.cu"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <random>
#include <numeric>
#include <set>
#include <string>
#include <memory>
#include <chrono>
#include <climits>
#include <dlfcn.h>
#include <functional>
#include <tuple>
#include <cmath>
#include <sstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <exception>
#include "wire.cuh"
extern "C" const void* mesh_fn();
extern "C" const void* meshpull_fn();

extern "C" const void *stamp_fn();
#ifdef STUDY_PHASE
#include "phase.cuh"
extern "C" const void *phase_fn();
#endif
extern "C" const void *sync_fn();
extern "C" const void *lift_fn();
extern "C" const void *marker_fn();
extern "C" const void *push_fn();
extern "C" const void *paged_fn();
extern "C" const void *gather_fn();
extern "C" const void *lanes_fn();
extern "C" const void *regs_fn();
namespace study {
using namespace region_snn;
using namespace warp_bench;
using std::vector;
using std::string;
using U=uint32_t;
using A=uint64_t;
constexpr unsigned nr=region_graph::roi_count;
template<class T, class... Rest> void logrow(T name,Rest... rest) {
    std::cout<<name;
    ((std::cout<<','<<rest),...);
    std::cout<<std::endl;
}
void require(bool ok,const char *message) {
    if(!ok) throw std::runtime_error(message);
}
struct DSU {
    vector<int> parent;
    DSU(int n):parent(n){std::iota(parent.begin(),parent.end(),0);}
    int root(int i) {while(i!=parent[i]){parent[i]=parent[parent[i]];i=parent[i];}return i;}
    void join(int x,int y){parent[root(x)]=root(y);}
    int count(){int n=0;for(int i=0;i<int(parent.size());i++)n+=root(i)==i;return n;}
};

// A graph cover is a capacity test, never a faster execution of the base graph.
// Keep an unshifted spanning tree. All the other cross-block pairs get opposite
// unit offsets in the two directions. The connectedness check is on ROI IDs.
#include "routes.hpp"
struct Model : Routes {
    std::set<std::pair<int,int>> twists;
    A directed=0, arcs=0, remote=0, twisted=0;
    explicit Model(bool exact=false){
        input(exact);
        if(!explicit_graph){
            DSU d(nr);
            std::map<std::pair<int,int>,vector<std::pair<int,int>>> pairs_by_owner;
            for(int i=0;i<int(nr);++i)for(int j:g.neighbors[i]){
                if(i<j){
                    if(g.block[i]==g.block[j])d.join(i,j);
                    else pairs_by_owner[std::minmax(g.block[i],g.block[j])].emplace_back(i,j);
                }
            }
            for(auto &item:pairs_by_owner){
                bool connects=false;
                for(auto edge:item.second)connects|=d.root(edge.first)!=d.root(edge.second);
                if(connects)for(auto e:item.second)d.join(e.first,e.second);
                else {twists.insert(item.first); twisted+=2*item.second.size();}
            }
            require(d.count()==1,"disconnected base input");
            for(int c=0;c<sheets;c++)for(U i=0;i<nr;i++)
                for(int j:g.neighbors[i]){
                    int sc=sender(c,g.block[i],g.block[j],sheets);
                    rows[c*nr+i].push_back(int(sc*nr)+j);
                }
        }
        encode();
        for(U i=0;i<regions;i++){
            U a=i%nr;
            directed+=A(g.tensor_tiles[a])*128*tensor_fanin+A(g.cuda_groups[a])*32*(inputs+1);
            for(int s:rows[i]){
                if(!explicit_graph)require(std::binary_search(rows[s].begin(),rows[s].end(),int(i)),"lift inverse");
                directed+=A(portal_lanes)*g.size[a];
                ++arcs;remote+=i/nr!=U(s)/nr||g.block[a]!=g.block[s%nr];
            }
        }
        if(!explicit_graph)require(connected==neurons,"the prescribed lift is disconnected");
        logrow("GRAPH",warps*sheets,tiles,groups,cells,neurons,regions,arcs,remote,directed,twisted*sheets);

    }
    int sender(int copy,int a,int b,int degree) const {
        if(!twists.count(std::minmax(a,b)))return copy;
        return (copy+degree+(a<b?1:-1))%degree;
    }
    vector<U> cover(int k) const {
        vector<U> table(compute_plan_words+size_t(k)*blocks*relay_plan_stride);
        std::copy_n(plan.begin(),compute_plan_words,table.begin());
        DSU d(nr*k);
        for(int c=0;c<k;c++) {
            for(int b=0;b<blocks;b++) {
                auto s=plan.data()+compute_plan_words+size_t(b)*relay_plan_stride;
                auto t=table.data()+compute_plan_words+size_t(c*blocks+b)*relay_plan_stride;
                std::copy_n(s,relay_plan_stride,t);
                for(U r=1;r<=s[0];r++)if(s[r]!=relay_detail::empty_source)
                    t[r]=s[r]+nr*sender(c,b,g.block[s[r]],k);
            }
            for(unsigned i=0;i<nr;i++)for(int j:g.neighbors[i]){
                int sc=sender(c,g.block[i],g.block[j],k);
                require(sender(sc,g.block[j],g.block[i],k)==c,"edge symmetry");
                d.join(c*nr+i,sc*nr+j);
            }
        }
        require(d.count()==1,"cover is not connected");
        return table;
    }
    // Decode the physical 10-bit mirror addresses, the owner block offsets
    // and the absolute read list. Recover actual source IDs *after* routing.
    // This catches a wrap or reversed shift even when two cells fire alike.
    vector<U> verified_cover() {
        require(!explicit_graph&&!setting("SNN_GROUPS"),"comparison needs the archived network");
        require(region_build_plan(plan.data(),plan.size())==0,"historical plan unavailable");
        auto old=cover(sheets);
        A checked=0,shifted=0;
        vector<int> from(nr);
        for(int owner=0;owner<blocks*sheets;++owner){
            std::fill(from.begin(),from.end(),-1);
            int c=owner/blocks, b=owner%blocks;
            auto relay=old.data()+compute_plan_words+owner*relay_plan_stride;
            for(U r=1;r<=relay[0];r++){
                U id=relay[r];if(id==relay_detail::empty_source)continue;
                require(id<regions && from[id%nr]<0,"conflicting mirrors");
                from[id%nr]=int(id);
            }
            for(int w=b*block_warps;w<(b+1)*block_warps;++w){
                auto p=old.data()+w*plan_stride;
                for(U a=0;a<(p[0]&255);++a){
                    vector<int> decoded;
                    for(U j=0;j<32*p[3];j++){
                        U word=p[4+j];
                        if(!(word&(1u<<(a*current_bits))))continue;
                        U slot=(word>>route_slot_shift)&route_slot_limit;
                        int s=word&remote_flag?from.at(slot):int(c*nr+p[2]+slot);
                        require(s>=0&&U(s)<regions,"missing source");
                        shifted+=s/int(nr)!=c;
                        decoded.push_back(s);
                    }
                    auto dst=c*nr+p[1]+a;
                    std::sort(decoded.begin(),decoded.end());
                    require(decoded==rows.at(dst),"routing changed a labelled edge");
                    checked+=decoded.size();
                }
            }
        }
        require(checked==arcs,"incomplete route check");
        logrow("SAME_GRAPH",regions,checked,shifted);
        return old;
    }
};

struct Last {
    vector<float> v;
    vector<U> s;
    void capture(const float* voltage,const U* spikes,size_t n){
        v.resize(n);s.resize(n);
        CUDA(cudaMemcpy(v.data(),voltage,n*sizeof(float),cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(s.data(),spikes,n*sizeof(U),cudaMemcpyDeviceToHost));
    }
    void compare(const Last& other,const string& label,bool exact=false)const{
        require(s.size()==other.s.size()&&!s.empty(),"comparable state dimensions");
        A dv=0,ds=0,on=0,ref=0;double l1=0;
        for(size_t i=0;i<s.size();i++){
            require(std::isfinite(v[i])&&std::isfinite(other.v[i])&&s[i]<=1&&other.s[i]<=1,"state integrity");
            dv+=v[i]!=other.v[i];ds+=s[i]!=other.s[i];on+=s[i];ref+=other.s[i];l1+=std::abs(v[i]-other.v[i]);
        }
        logrow("COMPARE",label,s.size(),on,ref,ds,dv,l1/s.size());
        if(exact)require(!ds&&!dv,"reference mismatch");
    }
};

// CPU oracle uses the explicit graph, no packed route words and no mailbox.
// All generated local coefficients and biases are multiples of 1/64; even
// the sum of absolute values in a tile fits in 11 significant binary bits.
Last reference(const Model& m,const vector<float>& weights,U ticks,const std::function<void(U,const Last&)>& observe={}) {
    using fast_reference::half_round; using fast_reference::half_fma; using fast_reference::device_cell;
    const auto& g=m.g;
    Last a; a.v.assign(m.neurons,0);a.s.assign(m.neurons,0);
    auto prev=a.s;
    const float leak=half_round(FAST_LIF_LEAK);
    for(U step=0;step<ticks;++step) {
        a.s.swap(prev);
        for(U u=0;u<m.regions;++u){
            int i=int(u%nr);
            U count=0;
            for(int s:m.rows[u]){
                int j=int(s%nr);
                int base=(int(s/nr)*warps+g.warp[j])*region_snn::cells+tensor_cells+32*g.cuda_first[j];
                for(int l=0;l<portal_lanes;l++)count+=prev[base+l];
            }
            const auto current=half_round(float(count)*region_snn::scale);
            int w=int(u/nr)*warps+g.warp[i], start=w*region_snn::cells, nt=g.tensor_tiles[i], nc=g.cuda_groups[i]*32;
            const float* slab=weights.data()+size_t(w)*region_snn::weight_stride;
            const float* tb=slab+tiles*256;
            const float* cw=tb+tensor_cells;
            const float* cb=cw+groups*inputs*32;
            const float* back=cb+groups*32;
            const int ti=g.tensor_first[i]*128,ci=g.cuda_first[i]*32;
            auto advance=[&](int idx,float drive){
                float value=half_fma(leak,a.v[start+idx],drive);
                a.s[start+idx]=value>=1;
                a.v[start+idx]=value>=1?0:value;
            };
            for(int t=0;t<nt;t++)for(int r=0;r<16;r++)for(int c=0;c<8;c++){
                int local=t*128+device_cell(r,c),dst=ti+local;
                float drive=tb[dst];
                for(int k=0;k<16;k++){
                    int src=ti+128*((t+1)%nt)+device_cell(8*(k/8)+c,k%8);
                    if(prev[start+src])drive+=slab[256*(t+g.tensor_first[i])+r*16+k];
                }
                if(local<nc)drive=half_fma(back[ci+local],prev[start+tensor_cells+ci+local],drive);
                advance(dst,half_round(drive+current));
            }
            for(int u=0;u<nc;u++){
                int idx=ci+u;
                float sum=half_round(cb[idx]+current);
                for(int e=0;e<inputs;e++)
                    sum=half_fma(cw[(idx/32*inputs+e)*32+idx%32],prev[start+ti+(u+128*e)%(nt*128)],sum);
                advance(tensor_cells+idx,sum);
            }
        }
        if(observe)observe(step+1,a);
    }
    return a;
}
// Export the logical input to a simulator on the same machine. All fields
// are little-endian, in device cell order, not generated from its output.
void write_input(const char* path,const Model& m,const vector<float>& w,const Last& last,U ticks,U seed) {
    static_assert(sizeof(U)==4 && sizeof(float)==4 && inputs==2);
    std::ofstream f(path,std::ios::binary);
    auto write=[&](const auto& x){f.write((const char*)x.data(),x.size()*sizeof(x[0]));};
    const auto& g=m.g;
    require(m.arcs<=UINT32_MAX&&A(warps)*m.sheets*(tensor_cells*16+2*groups*32)<=UINT32_MAX,"export v1 edge range");
    vector<U> h={1,m.neurons,m.regions,U(m.arcs),U(portal_lanes),U(tensor_cells),U(region_snn::cells),ticks,seed};
    write(h);write(vector<float>{fast_reference::half_round(FAST_LIF_LEAK),region_snn::scale});
    vector<U> labels(m.neurons),ports(m.neurons,m.regions*portal_lanes),off{0},sources;
    vector<float> bias(m.neurons);
    struct Edges {vector<U> a,b; vector<float> value;
        void put(U src,U dst,float weight){a.push_back(src);b.push_back(dst);value.push_back(weight);}
    } first,other;
    for(U id=0;id<m.regions;id++){
        int i=int(id%nr),warp=int(id/nr)*warps+g.warp[i];
        for(int src:m.rows[id])sources.push_back(src);
        off.push_back(sources.size());
        int start=warp*region_snn::cells, nt=g.tensor_tiles[i], nc=g.cuda_groups[i]*32;
        auto slab=w.data()+size_t(warp)*region_snn::weight_stride;
        auto tb=slab+tiles*256, cw=tb+tensor_cells,cb=cw+groups*inputs*32,back=cb+groups*32;
        int ti=g.tensor_first[i]*128,ci=g.cuda_first[i]*32;
        for(int t=0;t<nt;t++)for(int r=0;r<16;r++)for(int c=0;c<8;c++){
            int offset=t*128+fast_reference::device_cell(r,c);
            int dst=start+ti+offset; labels[dst]=id;bias[dst]=tb[ti+offset];
            for(int k=0;k<16;k++){
                int src=start+ti+128*((t+1)%nt)+fast_reference::device_cell(8*(k/8)+c,k%8);
                first.put(src,dst,slab[256*(t+g.tensor_first[i])+r*16+k]);
            }
            if(offset<nc)first.put(start+tensor_cells+ci+offset,dst,back[ci+offset]);
        }
        for(int u=0;u<nc;u++){
            int idx=ci+u,dst=start+tensor_cells+idx;
            labels[dst]=id;bias[dst]=cb[idx];
            if(u<portal_lanes)ports[dst]=id*portal_lanes+u;
            for(int e=0;e<inputs;e++)
                (e?other:first).put(start+ti+(u+128*e)%(nt*128),dst,cw[(idx/32*inputs+e)*32+idx%32]);
        }
    }
    write(labels);write(ports);write(off);write(sources);write(bias);
    for(auto ep:{&first,&other}){
        write(vector<U>{U(ep->a.size())});write(ep->a);write(ep->b);write(ep->value);
    }
    write(last.v);write(last.s);f.close();
    require(f.good(),"failed to export simulator input");
}

struct Distributed {
    string identity;
    vector<int> devices;
    A extra=0;
    bool identity_valid=true;
    double setup=0;
    virtual double run(U ticks,Last* z)=0;
    virtual void capture(Last& z)=0;
    virtual ~Distributed()=default;
};
struct Trial {
    std::shared_ptr<Distributed> linked;
    string name;
    const void *fn;
    int width,ctas,degree,poll;
    size_t shared;
    bool historical;
    MixedConfig cfg;
    vector<double> times;
    Trial(string n, const void* f, int w,int grid, int k,size_t sh, int period=1,bool old=false)
        :name(n),fn(f),width(w),ctas(grid),degree(k),poll(period),shared(sh),historical(old),
         cfg(config(f,w,sh)) {}
    bool fits()const{if(linked)return true;return name=="paged" ? cfg.blocks_per_sm>0 : runner().device.cooperativeLaunch&&ctas<=cfg.sms*cfg.blocks_per_sm;}
    void describe()const {
        logrow("KERNEL",name,width,ctas,degree,cfg.regs,cfg.local_bytes,cfg.shared_bytes,cfg.blocks_per_sm,int(fits()));
    }
};

template<class T>void upload(T* dst,const vector<T>& v){CUDA(cudaMemcpy(dst,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
struct Bench {
    const Model& m;
    U seed;
    int max_k;
    U *outgoing=nullptr,*incoming=nullptr;
    std::unique_ptr<DeviceBuffer<U>> extra_csr,clock_storage,paired_storage;
    U* clockptr=nullptr;
    std::function<void()> sample;
    vector<float> hostw;
    DeviceBuffer<float> weights,voltage;
    DeviceBuffer<U> plan,boxes,spikes,trace;
    Bench(const Model& graph,U s,int k):m(graph),seed(s),max_k(k),
        hostw(generate_weights(k*warps,s)),
        weights(hostw.size()),voltage(k*total_cells),
        plan(m.exact_input ? m.clock_plan.size() : compute_plan_words+size_t(k)*blocks*relay_plan_stride),
        boxes(m.exact_input ? 2*size_t(m.regions) : size_t(std::max(k,2))*nr),spikes(k*total_cells),trace(7*warps*64+size_t(k)*nr) {
        upload(weights.data,hostw);
        if(m.exact_input){
            require(k==m.sheets,"inconsistent clocked input");
            upload(plan.data,m.clock_plan);clockptr=plan.data;
        }else if(k==1)upload(plan.data,m.plan);
        else upload(plan.data,m.cover(k));
    }
    void adjacency(){
        if(!m.exact_input){
            clock_storage.reset(new DeviceBuffer<U>(m.clock_plan.size()));
            clockptr=clock_storage->data;
            upload(clockptr,m.clock_plan);
        }
        const bool symmetric=m.incoming==m.outgoing;
        const auto n=m.incoming.size(), z=m.outgoing.size();
        const auto capacity=7*warps*64+size_t(max_k)*nr;
        size_t free_b=0,total=0;CUDA(cudaMemGetInfo(&free_b,&total));
        // trace is idle during these modes. Preserve at least a pull plan
        // (ordinary non-cooperative fallback) whenever it fits. The two
        // orientations can also use separate contiguous allocations.
        auto extra=[&](size_t words)->U* {
            if(words>free_b/sizeof(U))return nullptr;
            extra_csr.reset(new DeviceBuffer<U>(words));
            return extra_csr->data;
        };
        if(symmetric){
            incoming=n<=capacity?trace.data:extra(n);
            outgoing=incoming;
        }else if(n+z<=capacity){
            incoming=trace.data;outgoing=incoming+n;
        }else if(std::max(n,z)<=capacity){
            if(n<z){outgoing=trace.data;incoming=extra(n);}
            else {incoming=trace.data;outgoing=extra(z);}
            if(!incoming){incoming=trace.data;outgoing=nullptr;}
        }else if(n<=capacity){
            incoming=trace.data;outgoing=extra(z);
        }else if(z<=capacity){
            incoming=extra(n);outgoing=trace.data;
        }else if(n+z<=free_b/sizeof(U)){
            incoming=extra(n+z);outgoing=incoming+n;
        }else{
            incoming=extra(n);
            if(!incoming)outgoing=extra(z);
        }
        if(incoming)upload(incoming,m.incoming);
        if(outgoing&&!symmetric)upload(outgoing,m.outgoing);
        logrow("CSR",((incoming?n:0)+(outgoing&&!symmetric?z:0))*sizeof(U),int(symmetric),int(bool(extra_csr)));
    }
    double run(const Trial& t,U ticks,Last* out=nullptr,U* timing=nullptr) {
        auto& r=runner();
        if(t.linked)return t.linked->run(ticks,out);
        require(t.fits(),"nonresident launch");
        if(t.historical) {
            const auto x=run_variant(m.plan.data(),ticks,seed,t.poll,0,t.name!="direct");
            if(out)out->capture(r.output.voltage,r.output.spikes,total_cells);
            require(x.elapsed_us>0,"historical launch");
            return x.elapsed_us;
        }
        require(t.degree==1||t.degree==max_k,"inconsistent plan");
        require((t.name=="phase")==bool(timing),"timing buffer for phase only");
        if(t.name=="stamp"||timing)upload(plan.data,m.plan);

        bool clocked=!timing&&t.name!="marker"&&t.name!="stamp"&&t.name!="cover";
        U* active_plan=clocked?clockptr:(paired_storage?paired_storage->data:plan.data);
        require(active_plan&&(!clocked||t.degree==m.sheets),"plan not initialized");
        int period=clocked?t.degree:t.poll;
        size_t count=clocked?2*size_t(m.regions):size_t(std::max(2,t.degree))*nr;
        CUDA(cudaMemsetAsync(boxes.data,0,sizeof(U)*count));
        U* no_sweeps=nullptr;
        U* trace_ptr=(t.name=="stamp" || t.name=="marker")?trace.data:(t.name=="push"?outgoing:
            ((t.name=="gather"||t.name=="paged")?incoming:nullptr));
        if(timing)trace_ptr=timing;
        void* arg[]={&weights.data,&active_plan,&boxes.data,&voltage.data,&spikes.data,&ticks,&period,&trace_ptr,&no_sweeps};
        CUDA(cudaEventRecord(r.start));
        if(t.name=="paged"){
            U step;arg[5]=&step;
            for(step=0;step<ticks;++step)
                CUDA(cudaLaunchKernel(t.fn,t.ctas,t.width*32,arg,t.shared,nullptr));
        }else CUDA(cudaLaunchCooperativeKernel(t.fn,t.ctas,t.width*32,arg,t.shared,nullptr));
        CUDA(cudaEventRecord(r.end));
        if(sample){
            CUDA(cudaEventSynchronize(r.start));
            sample();
        }
        CUDA(cudaEventSynchronize(r.end));
        float ms=0; CUDA(cudaEventElapsedTime(&ms,r.start,r.end));
        if(out)out->capture(voltage.data,spikes.data,t.degree*total_cells);
        require(ms>0,"empty timing");
        return ms*1000.;
    }
    void report_delivery(U ticks) {
        vector<U> stats(7*warps*64+nr);
        CUDA(cudaMemcpy(stats.data(),trace.data,sizeof(U)*stats.size(),cudaMemcpyDeviceToHost));
        struct Count {
            A arcs=0,fresh=0,held=0,empty=0,regress=0,sent=0,distinct=0,used=0;
        } sums[2];
        for(int w=0;w<warps;w++){
            auto p=m.plan.data()+w*plan_stride;
            for(int lane=0;lane<64;lane++){
                U route=p[4+lane];
                if(!route)continue;
                bool remote=(route&remote_flag)!=0;
                U src=((route>>route_slot_shift)&route_slot_limit)+(remote?0:p[2]);
                auto x=stats.data()+7*(w*64+lane);
                int multiplicity=__builtin_popcount(route&route_multiplier_mask);
                auto& c=sums[remote];
                c.arcs+=multiplicity;
                c.fresh+=A(multiplicity)*x[1];c.held+=A(multiplicity)*x[2];
                c.empty+=A(multiplicity)*x[3];c.regress+=A(multiplicity)*x[4];
                c.sent+=A(multiplicity)*stats[7*warps*64+src];
                c.distinct+=A(multiplicity)*x[5];c.used+=A(multiplicity)*x[6];
            }
        }
        require(sums[0].arcs+sums[1].arcs==m.arcs && sums[1].arcs==m.remote,"route count mismatch");
        for(int j=0;j<2;j++){
            auto c=sums[j];
            require(c.fresh+c.held+c.empty+c.regress==c.arcs*ticks,"tag accounting");
            logrow("DELIVERY",j?"remote":"local",ticks,c.arcs,c.arcs*(ticks-1),c.fresh,c.held,c.empty,c.regress,c.sent,c.distinct,c.used);
            if(!c.regress)require(c.distinct<=c.sent&&c.fresh<=c.arcs*(ticks-1),"tag invariants");
        }
    }
};

static double median(vector<double> a) {
    std::sort(a.begin(),a.end());
    return .5*(a[(a.size()-1)/2]+a[a.size()/2]);
}
static void describe_device() {
    const auto& d=runner().device;
    size_t free_b,total;CUDA(cudaMemGetInfo(&free_b,&total));
    logrow("DEVICE",d.name,d.major,d.minor,d.multiProcessorCount,d.regsPerMultiprocessor,d.maxThreadsPerBlock,
           d.sharedMemPerMultiprocessor,d.cooperativeLaunch,free_b,total);
}
// Steady one-hot source audit. With all synapses zero and a 1.0 bias on
// the 30 portal neurons of exactly one source, its packet has count P.
// Every other portal is silent: a single P/2048 input cannot raise an
// initially silent cell to threshold with the specified leak.
int markers(Bench& b,Trial t,U ticks) {
    const Model& m=b.m;
    const auto& g=m.g;
    const unsigned k=t.degree;
    require(t.fits(),"tracing launch must be resident");
    require(m.arcs>0&&portal_lanes*region_snn::scale<1-fast_reference::half_round(FAST_LIF_LEAK),
            "passive destinations may fire");
    CUDA(cudaMemset(b.weights.data,0,b.hostw.size()*sizeof(float)));
    vector<float> ones(portal_lanes,1.f);
    vector<U> received(k*nr),expected(k*nr);
    A local=0,untwisted=0,shifted=0,missing=0,extra=0,wrong=0;
    double elapsed=0;
    for(unsigned src=0;src<k*nr;++src){
        unsigned c=src/nr, j=src%nr;
        auto portal=b.weights.data+size_t(c*warps+g.warp[j])*region_snn::weight_stride+
            tiles*256+tensor_cells+groups*inputs*32+32*g.cuda_first[j];
        upload(portal,ones);
        CUDA(cudaMemset(b.trace.data,0xff,received.size()*sizeof(U)));
        elapsed+=b.run(t,ticks);
        CUDA(cudaMemcpy(received.data(),b.trace.data,sizeof(U)*received.size(),cudaMemcpyDeviceToHost));
        CUDA(cudaMemset(portal,0,portal_lanes*sizeof(float)));
        std::fill(expected.begin(),expected.end(),0);
        // Traverse outgoing graph edges; the production plan uses incoming lists.
        for(int i:g.neighbors[j]) {
            const int a=g.block[j],z=g.block[i];
            int dest=c;
            if(a==z)++local;
            else if(!m.twists.count(std::minmax(a,z)))++untwisted;
            else {++shifted;dest=(int(c)+int(k)+(a<z?1:-1))%int(k);}
            expected[dest*nr+i]+=portal_lanes;
        }
        for(size_t dst=0;dst<expected.size();++dst)if(received[dst]!=expected[dst]){
            if(received[dst]==0)++missing;
            else if(expected[dst]==0)++extra;
            else ++wrong;
            if(missing+extra+wrong==1)logrow("FIRST_MARKER_DIFF",src,dst,received[dst],expected[dst]);
        }
    }
    require(shifted==k*m.twisted&&local+untwisted+shifted==k*m.arcs,"marker coverage");
    logrow("MARKER",ticks,k,k*nr,A(k*nr)*k*nr,local,untwisted,shifted,missing,extra,wrong,elapsed);
    return (missing||extra||wrong)?2:0;
}


#include "node.hpp"
#include "execution.hpp"
#include "admission.hpp"
#include "opening.hpp"
#include "transport.hpp"
#include "paired.hpp"

U natural(const char* arg){
    string s(arg);
    require(!s.empty()&&s.find_first_not_of("0123456789")==string::npos,"expected unsigned integer");
    auto x=std::stoull(s);
    require(x<=UINT32_MAX,"unsigned integer overflow");
    return U(x);
}
string cache(const char* exe){
    if(auto p=setting("SNN_EVIDENCE"))return p;
    return string(exe)+".panels";
}
int execute(int argc,char** argv){
    auto start=StudyClock::now();
    const string task(argv[1]);
    const bool audit=task=="--trajectory",panel=task=="--panel",pair=task=="--paired",cross=task=="--transport";
    require(audit?argc==4:((pair||cross)?argc==6:(argc==5||(!panel&&argc==6))),
            "--auto TICKS REQUESTS SEED [EXPORT] | --trajectory TICKS SEED | --panel TICKS PAIRS SEED | --paired TICKS PAIRS SEED WARMUPS | --transport TICKS PAIRS SEED WARMUPS");
    U ticks=natural(argv[2]),work=audit?1:natural(argv[3]),seed=natural(argv[audit?3:4]);
    require(ticks&&work,"positive ticks and requests required");
    std::cout<<std::setprecision(12);
    describe_device();
    Model m(true);
    size_t free_b,total;CUDA(cudaMemGetInfo(&free_b,&total));
    const size_t need=sizeof(U)*(size_t(region_snn::weight_stride)*warps*m.sheets+2*size_t(m.neurons)+m.clock_plan.size()+3*size_t(m.regions)+7*warps*64);
    logrow("DEVICE_BUDGET",need,free_b,total);
    auto cpu=[&](){
        require(!audit&&!panel&&!pair&&!cross,"no GPU candidate for requested comparison");
        auto w=generate_weights(warps*m.sheets,seed);
        Last z;
        for(U i=0;i<work;i++)z=reference(m,w,ticks);
        if(argc==6)write_input(argv[5],m,w,z,ticks,seed);
        logrow("CPU_END",ticks,work,m.connected,elapsed(start),std::accumulate(z.s.begin(),z.s.end(),A(0)));
        return 0;
    };
    if(free_b<need)return cpu();
    Bench b(m,seed,m.sheets);
    b.adjacency();
    auto all=plans(b);
    auto path=cache(argv[0]);
    Admission admission;
    Opening opening;
    auto opening_start=StudyClock::now();
    bool profiled=false;
    if(!pair&&!cross&&!panel&&!audit){
        std::ifstream previous(path);
        if(previous){
            unsigned mw=0;double price=0;string first,key;
            std::getline(previous,first);
            std::istringstream header(first);
            if((header>>mw>>price)&&mw&&price>0&&std::isfinite(price)&&std::getline(previous,key)){
                auto prefix=signature(b,all,ticks,mw);
                profiled=key.size()>prefix.size()&&key.compare(0,prefix.size(),prefix)==0
                         &&key.find("/link/",prefix.size())!=string::npos;
            }
        }
    }
    if(profiled)opening.choose(path,b,all,ticks,work,opening_start);
    if(cross||panel||(!pair&&!audit&&!opening.paid))
        admission.begin(path,b,all,ticks,work,cross||panel);
    auto connecting=StudyClock::now();
    if(opening.paid)node::extend(b,all,true,true,opening.limit);
    else if(!pair&&admission.choice!=0)
        node::extend(b,all,audit||panel||cross||admission.choice==1,panel,SIZE_MAX,panel?&opening.ready:nullptr);
    admission.activation=elapsed(connecting);
    if(!pair)logrow("ACTIVATION_US",admission.activation);
    if(all.empty())return cpu();
    logrow("READY",ticks,work,seed,all.size(),elapsed(start));
    if(cross)return transport(b,all,ticks,work,natural(argv[5]),elapsed(start),admission);
    if(pair)return comparison(b,all,m.verified_cover(),ticks,work,natural(argv[5]),path);
    if(panel){
        int code=compare_layouts(b,all,ticks,work,path);
        opening.record(path,admission,b,all,ticks);
        return code;
    }
    if(audit)return check_prefixes(b,all,ticks);

    auto fit=StudyClock::now();
    // A recommendation to open remote contexts never bypasses the
    // current occupancy, memory and connectivity checks.
    size_t preset=all.size();
    if(admission.choice==1)for(size_t i=0;i<all.size();++i)
        if(all[i].linked&&all[i].linked->identity==admission.layout)preset=i;
    auto projected=opening.match(b,all,ticks);
    auto decision=adapt(b,all,ticks,work,work-1,profiled?string():path,preset,projected);
    auto& t=all[decision.action];
    size_t probes=decision.device.size();
    for(size_t i=probes;i<work;++i)decision.device.push_back(b.run(t,ticks));
    double wall=elapsed(fit);
    double service=elapsed(start);
    Last z;
    if(t.linked)t.linked->capture(z);
    else z.capture(b.voltage.data,b.spikes.data,m.neurons);
    if(argc==6)write_input(argv[5],m,b.hostw,z,ticks,seed);
    auto span=elapsed(start);
    double med=median(decision.device);
    logrow("AUTO",t.name,t.width,ticks,work,seed,m.neurons,m.directed,m.connected,probes,
           med,ticks*1e-6*m.neurons/med,wall/work,service/work,span/work);
    std::cout<<"AUTO_SAMPLE";for(double x:decision.device)std::cout<<','<<x;std::cout<<std::endl;
    logrow("AUTO_END",work,std::accumulate(z.s.begin(),z.s.end(),A(0)));
    return 0;
}
#ifdef STUDY_PHASE
#include "phase.hpp"
#endif
int run(int argc,char**argv) {
#ifdef STUDY_PHASE
    if(argc>1&&string(argv[1])=="--phase"){
        require(argc==5,"--phase TICKS SEED FILE");
        std::cout<<std::setprecision(12);describe_device();
        return audit_phase(natural(argv[2]),natural(argv[3]),argv[4]);
    }
#endif
    if(argc>1&&(string(argv[1])=="--transport"||string(argv[1])=="--paired"||string(argv[1])=="--auto"||string(argv[1])=="--trajectory"||string(argv[1])=="--panel"))
        return execute(argc,argv);
    bool audit=argc==3&&string(argv[1])=="--marker";
    if(audit)std::swap(argv[1],argv[2]);
    if(!audit&&argc!=5&&argc!=6) throw std::invalid_argument("measure TICKS SAMPLES SEED WARMUPS [EXPORT] | --marker TICKS");
    U ticks=std::stoul(argv[1]); int samples=audit?1:std::stoi(argv[2]);U seed=audit?0:std::stoul(argv[3]);int warmups=audit?0:std::stoi(argv[4]);
    require(ticks>=2&&ticks<=std::min(0xffffffffu/unsigned(portal_lanes),0xffffffffu>>5)&&samples>0&&warmups>=0,"bad measurement arguments");
    std::cout<<std::setprecision(12); describe_device();
    const auto& device=runner().device;
    Model m;
    auto relay=dispatch(true,false),direct=dispatch(false,false);
    vector<Trial> tests;
    auto append=[&](Trial t){ t.describe();if(t.fits())tests.push_back(t); };
    append({"relay",relay.fn,relay.physical_warps,blocks,1,relay.shared,1,true});
    append({"direct",direct.fn,direct.physical_warps,blocks,1,direct.shared,1,true});
    append({"frozen",relay.fn,relay.physical_warps,blocks,1,relay.shared,publish_only,true});
    Trial stamp("stamp",stamp_fn(),relay.physical_warps,blocks,1,relay.shared);
    stamp.describe();
    Trial cover("cover",lift_fn(),relay.physical_warps,blocks,1,relay.shared);
    size_t free_b,total;CUDA(cudaMemGetInfo(&free_b,&total));
    const size_t resident=size_t(cover.cfg.sms)*cover.cfg.blocks_per_sm/blocks;
    const size_t per_copy=4*(size_t(weight_stride)*warps+2*total_cells+2*nr+blocks*relay_plan_stride);
    const size_t base_reserve=per_copy+4*(compute_plan_words*3+nr*hybrid_cta::stride_words+nr+7*warps*64);
    int k=int(std::min(resident,free_b>base_reserve?(free_b-base_reserve)/per_copy:0));
    if(!m.twists.size()) k=std::min(k,1);
    k=std::max(1,k);
    if(k>1){cover.degree=k;cover.ctas=blocks*k;append(cover);}
    Bench b(m,seed,k);
    if(audit) {
        Trial t("marker",marker_fn(),relay.physical_warps,k*blocks,k,relay.shared);
        t.describe();
        return markers(b,t,ticks);
    }
    b.adjacency();
    auto choices=plans(b);
    size_t paid=0;
    require(!tests.empty()||!choices.empty(),"no feasible paths for this input");
    // Historical comparison has a fixed contract. Use only its requested
    // warmups to learn; freeze a single clocked action for the timed samples.
    if(!choices.empty()){
        auto choice=adapt(b,choices,ticks,A(samples)+warmups,warmups,cache(argv[0]));
        auto& t=choices[choice.action];
        paid=choice.device.size();
        Last result;b.run(t,2,&result);
        result.compare(reference(m,b.hostw,2),"cpu_"+t.name+"_w"+std::to_string(t.width),true);
        tests.push_back(t);
    }
    auto clocked=[](const Trial& t){return !t.historical&&t.degree==1;};
    std::mt19937 rng(seed);
    for(int r=-warmups;r<samples;r++){
        std::shuffle(tests.begin(),tests.end(),rng);
        for(auto& t:tests){
            if(clocked(t)&&r<0&&size_t(r+warmups)<paid)continue;
            double us=b.run(t,ticks);
            if(r>=0)t.times.push_back(us);
        }
    }
    std::map<string,Last> final;
    for(auto& t:tests) {
        string label=clocked(t)?"sync":t.name;
        double us=median(t.times);
        logrow("RATE",label,seed,ticks,samples,t.width,t.ctas,t.degree*total_cells,t.degree*m.directed,us,ticks*1e-6*(t.degree*total_cells)/us);
        std::cout<<"RAW,"<<label;
        for(double x:t.times)std::cout<<','<<x;
        std::cout<<std::endl;
        auto& a=final[label];b.run(t,ticks,&a);
        if(label=="relay"||label=="sync"){
            Last again;b.run(t,ticks,&again);again.compare(a,label+"_repeat",label=="sync");
        }
    }
    if(final.count("relay")){
        for(string x:{"sync","direct","frozen"})
            if(final.count(x))final[x].compare(final["relay"],x+"_vs_relay");
    }
    if(argc==6){ require(final.count("sync"),"export needs the clocked reference");write_input(argv[5],m,b.hostw,final.at("sync"),ticks,seed); }
    if(stamp.fits()){
        double us=b.run(stamp,ticks);
        logrow("INSTRUMENT",seed,ticks,us,ticks*1e-6*total_cells/us);
        b.report_delivery(ticks);
    }
    logrow("DONE",seed);
    return 0;
}
}
int main(int argc,char** argv) {
    try { return study::run(argc,argv); }
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
