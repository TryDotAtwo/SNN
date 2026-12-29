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

extern "C" const void *stamp_fn();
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
        DSU d(nr);
        std::map<std::pair<int,int>,vector<std::pair<int,int>>> pairs_by_owner;
        for(int i=0;i<int(nr);++i){
            directed+=A(g.tensor_tiles[i])*128*tensor_fanin+A(g.cuda_groups[i])*32*(inputs+1);
            for(int j:g.neighbors[i]){
                if(!exact)require(std::binary_search(g.neighbors[j].begin(),g.neighbors[j].end(),i),"bidirectional cover required");
                directed+=A(portal_lanes)*g.size[i];
                ++arcs;remote+=g.block[i]!=g.block[j];
                if(!exact&&i<j){
                    if(g.block[i]==g.block[j]) d.join(i,j);
                    else pairs_by_owner[std::minmax(g.block[i],g.block[j])].emplace_back(i,j);
                }
            }
        }
        for(auto &item:pairs_by_owner){
            bool connects=false;
            for(auto edge:item.second) connects|=d.root(edge.first)!=d.root(edge.second);
            if(connects)for(auto e:item.second)d.join(e.first,e.second);
            else {twists.insert(item.first); twisted+=2*item.second.size();}
        }
        if(!exact)require(d.count()==1,"disconnected input");
        logrow("GRAPH",warps,tiles,groups,cells,total_cells,nr,arcs,remote,directed,twisted);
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
    Last a; a.v.assign(total_cells,0);a.s.assign(total_cells,0);
    auto prev=a.s;
    const float leak=half_round(FAST_LIF_LEAK);
    for(U step=0;step<ticks;++step) {
        a.s.swap(prev);
        for(int i=0;i<int(nr);++i){
            U count=0;
            for(int j:g.neighbors[i]){
                int base=g.warp[j]*region_snn::cells+tensor_cells+32*g.cuda_first[j];
                for(int l=0;l<portal_lanes;l++)count+=prev[base+l];
            }
            const auto current=half_round(float(count)*region_snn::scale);
            int w=g.warp[i], start=w*region_snn::cells, nt=g.tensor_tiles[i], nc=g.cuda_groups[i]*32;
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
    vector<U> h={1,U(total_cells),nr,U(m.arcs),U(portal_lanes),U(tensor_cells),U(region_snn::cells),ticks,seed};
    write(h);write(vector<float>{fast_reference::half_round(FAST_LIF_LEAK),region_snn::scale});
    vector<U> labels(total_cells),ports(total_cells,nr*portal_lanes),off{0},sources;
    vector<float> bias(total_cells);
    struct Edges {vector<U> a,b; vector<float> value;
        void put(U src,U dst,float weight){a.push_back(src);b.push_back(dst);value.push_back(weight);}
    } first,other;
    for(unsigned i=0;i<nr;i++){
        for(int src:g.neighbors[i])sources.push_back(src);
        off.push_back(sources.size());
        int start=g.warp[i]*region_snn::cells, nt=g.tensor_tiles[i], nc=g.cuda_groups[i]*32;
        auto slab=w.data()+g.warp[i]*region_snn::weight_stride;
        auto tb=slab+tiles*256, cw=tb+tensor_cells,cb=cw+groups*inputs*32,back=cb+groups*32;
        int ti=g.tensor_first[i]*128,ci=g.cuda_first[i]*32;
        for(int t=0;t<nt;t++)for(int r=0;r<16;r++)for(int c=0;c<8;c++){
            int offset=t*128+fast_reference::device_cell(r,c);
            int dst=start+ti+offset; labels[dst]=i;bias[dst]=tb[ti+offset];
            for(int k=0;k<16;k++){
                int src=start+ti+128*((t+1)%nt)+fast_reference::device_cell(8*(k/8)+c,k%8);
                first.put(src,dst,slab[256*(t+g.tensor_first[i])+r*16+k]);
            }
            if(offset<nc)first.put(start+tensor_cells+ci+offset,dst,back[ci+offset]);
        }
        for(int u=0;u<nc;u++){
            int idx=ci+u,dst=start+tensor_cells+idx;
            labels[dst]=i;bias[dst]=cb[idx];
            if(u<portal_lanes)ports[dst]=i*portal_lanes+u;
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

struct Trial {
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
    bool fits()const{return name=="paged" ? cfg.blocks_per_sm>0 : runner().device.cooperativeLaunch&&ctas<=cfg.sms*cfg.blocks_per_sm;}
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
    std::unique_ptr<DeviceBuffer<U>> extra_csr;
    vector<float> hostw;
    DeviceBuffer<float> weights,voltage;
    DeviceBuffer<U> plan,boxes,spikes,trace;
    Bench(const Model& graph,U s,int k):m(graph),seed(s),max_k(k),
        hostw(generate_weights(k*warps,s)),
        weights(hostw.size()),voltage(k*total_cells),
        plan(compute_plan_words+size_t(k)*blocks*relay_plan_stride),
        boxes(size_t(std::max(k,2))*nr),spikes(k*total_cells),trace(7*warps*64+size_t(k)*nr) {
        upload(weights.data,hostw);
        if(k==1)upload(plan.data,m.plan);
        else upload(plan.data,m.cover(k));
    }
    void adjacency(){
        const bool symmetric=m.incoming==m.outgoing;
        const auto n=m.incoming.size(), both=n+(symmetric?0:m.outgoing.size());
        const auto capacity=7*warps*64+size_t(max_k)*nr;
        size_t free_b=0,total=0;CUDA(cudaMemGetInfo(&free_b,&total));
        U* ptr=trace.data;
        if(both>capacity){
            if(both*sizeof(U)>free_b){
                if(n<=capacity){incoming=ptr;upload(incoming,m.incoming);}
                return;
            }
            extra_csr.reset(new DeviceBuffer<U>(both));
            ptr=extra_csr->data;
        }
        incoming=ptr;
        upload(incoming,m.incoming);
        if(symmetric)outgoing=incoming;
        else {outgoing=ptr+n;upload(outgoing,m.outgoing);}
        logrow("CSR",both*sizeof(U),int(symmetric),int(bool(extra_csr)));
    }
    double run(const Trial& t,U ticks,Last* out=nullptr) {
        auto& r=runner();
        require(t.fits(),"nonresident launch");
        if(t.historical) {
            const auto x=run_variant(m.plan.data(),ticks,seed,t.poll,0,t.name!="direct");
            if(out)out->capture(r.output.voltage,r.output.spikes,total_cells);
            require(x.elapsed_us>0,"historical launch");
            return x.elapsed_us;
        }
        require(t.degree==1||t.degree==max_k,"inconsistent plan");
        if(t.name=="stamp")upload(plan.data,m.plan);

        CUDA(cudaMemsetAsync(boxes.data,0,sizeof(U)*std::max(2,t.degree)*nr));
        int period=t.poll;
        U* no_sweeps=nullptr;
        U* trace_ptr=(t.name=="stamp" || t.name=="marker")?trace.data:(t.name=="push"?outgoing:
            ((t.name=="gather"||t.name=="paged")?incoming:nullptr));
        void* arg[]={&weights.data,&plan.data,&boxes.data,&voltage.data,&spikes.data,&ticks,&period,&trace_ptr,&no_sweeps};
        CUDA(cudaEventRecord(r.start));
        if(t.name=="paged"){
            U step;arg[5]=&step;
            for(step=0;step<ticks;++step)
                CUDA(cudaLaunchKernel(t.fn,t.ctas,t.width*32,arg,t.shared,nullptr));
        }else CUDA(cudaLaunchCooperativeKernel(t.fn,t.ctas,t.width*32,arg,t.shared,nullptr));
        CUDA(cudaEventRecord(r.end)); CUDA(cudaEventSynchronize(r.end));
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


#include "execution.hpp"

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
    const bool audit=task=="--trajectory",panel=task=="--panel";
    require(audit?argc==4:(argc==5||(!panel&&argc==6)),
            "--auto TICKS REQUESTS SEED [EXPORT] | --trajectory TICKS SEED | --panel TICKS PAIRS SEED");
    U ticks=natural(argv[2]),work=audit?1:natural(argv[3]),seed=natural(argv[audit?3:4]);
    require(ticks&&work,"positive ticks and requests required");
    std::cout<<std::setprecision(12);
    describe_device();
    Model m(true);
    size_t free_b,total;CUDA(cudaMemGetInfo(&free_b,&total));
    const size_t need=sizeof(U)*(size_t(region_snn::weight_stride)*warps+2*total_cells+plan_words+2*nr+7*warps*64+nr);
    logrow("DEVICE_BUDGET",need,free_b,total);
    auto cpu=[&](){
        require(!audit&&!panel,"no GPU candidate for requested comparison");
        auto w=generate_weights(warps,seed);
        Last z;
        for(U i=0;i<work;i++)z=reference(m,w,ticks);
        if(argc==6)write_input(argv[5],m,w,z,ticks,seed);
        logrow("CPU_END",ticks,work,m.connected,elapsed(start),std::accumulate(z.s.begin(),z.s.end(),A(0)));
        return 0;
    };
    if(free_b<need)return cpu();
    Bench b(m,seed,1);
    b.adjacency();
    auto all=plans(b);
    if(all.empty())return cpu();
    auto path=cache(argv[0]);
    logrow("READY",ticks,work,seed,all.size(),elapsed(start));
    if(panel)return compare_layouts(b,all,ticks,work,path);
    if(audit)return check_prefixes(b,all,ticks);

    auto fit=StudyClock::now();
    auto decision=adapt(b,all,ticks,work,work-1,path);
    auto& t=all[decision.action];
    size_t probes=decision.device.size();
    for(size_t i=probes;i<work;++i)decision.device.push_back(b.run(t,ticks));
    double wall=elapsed(fit);
    double service=elapsed(start);
    Last z;z.capture(b.voltage.data,b.spikes.data,total_cells);
    if(argc==6)write_input(argv[5],m,b.hostw,z,ticks,seed);
    auto span=elapsed(start);
    double med=median(decision.device);
    logrow("AUTO",t.name,t.width,ticks,work,seed,total_cells,m.directed,m.connected,probes,
           med,ticks*1e-6*total_cells/med,wall/work,service/work,span/work);
    std::cout<<"AUTO_SAMPLE";for(double x:decision.device)std::cout<<','<<x;std::cout<<std::endl;
    logrow("AUTO_END",work,std::accumulate(z.s.begin(),z.s.end(),A(0)));
    return 0;
}
int run(int argc,char**argv) {
    if(argc>1&&(string(argv[1])=="--auto"||string(argv[1])=="--trajectory"||string(argv[1])=="--panel"))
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
    const size_t base_reserve=per_copy+4*(compute_plan_words*2+nr*hybrid_cta::stride_words+nr+7*warps*64);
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
