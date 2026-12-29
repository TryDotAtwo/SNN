#include <iomanip>
// Batch-one service and interventions. Use the archived binning routine unchanged.
#define main archived_bin_main
#include "../../training/shd/prepare_shd.cpp"
#undef main
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <cstdlib>

using Clock=std::chrono::steady_clock;
struct Metric { double loss,accuracy,seconds; uint32_t samples,updates; };
struct Report { int changed=0,abs_delta=0,pred=-1,self=-1,other=-1,zero=-1,position=-1; double us=0; };

template<class P> P symbol(void* d,const char* name) {
    auto f=reinterpret_cast<P>(dlsym(d,name));
    if(!f)throw std::runtime_error(name);
    return f;
}
template<class T> std::vector<T> read_array(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    auto size=f.tellg();
    check(size>0&&size%sizeof(T)==0,"input length");
    std::vector<T> v(size/sizeof(T));f.seekg(0);
    check(bool(f.read((char*)v.data(),size)),"file read");return v;
}
static std::vector<int> shuffled(int n,uint64_t& state){
    std::vector<int> p(n);
    std::iota(p.begin(),p.end(),0);
    for(int tail=n-1;tail>0;--tail){
        uint64_t x=(state+=0x9e3779b97f4a7c15ULL);
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        std::swap(p[tail],p[(x^(x>>31))%(tail+1)]);
    }
    return p;
}
static std::vector<int> donors(int n){
    uint64_t state=1;
    for(;;){
        auto p=shuffled(n,state);
        int j=0;
        while(j<n&&p[j]!=j)++j;
        if(j==n)return p;
    }
}

int main(int argc,char** argv) try {
    check(argc==7||argc==8,"service MODE SO CHECKPOINT H5 TRAIN|TEST PREFIX [HEAD|COUNTS]");
    std::string mode=argv[1],prefix=argv[6];
    bool fits=mode=="fits",replay=mode=="replay",cut=mode=="cut",training_scan=mode=="train-scan",trim=mode=="trim";
    bool census=mode=="census"||training_scan;
    bool extract=mode=="features"||mode=="direct",direct=mode=="direct";
    bool timed=mode=="service"||fits;
    check(timed||extract||replay||cut||census||trim,"unknown mode");
    check(std::string(argv[5])=="TRAIN"||std::string(argv[5])=="TEST","split");
    const hsize_t samples=std::string(argv[5])=="TRAIN"?8156:2264;
    int n=int(samples);
    uint64_t state=0x5348445f494e4645ULL;
    auto order=shuffled(n,state),donor=donors(n);
    const char* input=argv[4];
    const File file(H5Fopen(input, H5F_ACC_RDONLY, H5P_DEFAULT), "cannot open input HDF5 file");
    const Dataset labels_ds(H5Dopen2(file, "/labels", H5P_DEFAULT), "cannot open /labels");
    const Dataset times(H5Dopen2(file, "/spikes/times", H5P_DEFAULT), "cannot open /spikes/times");
    const Dataset units(H5Dopen2(file, "/spikes/units", H5P_DEFAULT), "cannot open /spikes/units");
    const Space labels_space(H5Dget_space(labels_ds), "cannot open /labels dataspace");
    const Space times_space(H5Dget_space(times), "cannot open /spikes/times dataspace");
    const Space units_space(H5Dget_space(units), "cannot open /spikes/units dataspace");
    validate_dataset(labels_ds, labels_space, samples, H5T_INTEGER, false, "/labels");
    validate_dataset(times, times_space, samples, H5T_FLOAT, true, "/spikes/times");
    validate_dataset(units, units_space, samples, H5T_INTEGER, true, "/spikes/units");

    const Type double_vlen(H5Tvlen_create(H5T_NATIVE_DOUBLE), "cannot create HDF5 VLEN double type");
    const Type int_vlen(H5Tvlen_create(H5T_NATIVE_INT32), "cannot create HDF5 VLEN int32 type");
    std::vector<std::int64_t> labels_raw(samples);
    check(H5Dread(labels_ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, labels_raw.data()) >= 0,
          "cannot read /labels");
    const Space space(H5Screate_simple(1,&samples,nullptr),"split dataspace");
    const VlenBatch ts(times,times_space,double_vlen,space,0,samples);
    const VlenBatch us(units,units_space,int_vlen,space,0,samples);
    std::vector<uint8_t> frame(ticks*fine_features);
    Stats stats;
    auto encode=[&](int i){
        std::fill(frame.begin(),frame.end(),0);
        encode_sample(frame.data(),ts[i],us[i],i,fine_features,stats);
    };
    auto labels=[&]{
        std::ofstream out(prefix+".y",std::ios::binary);
        for(auto y:labels_raw){
            check(y>=0&&y<classes,"label");
            out.put(char(y));
        }
        out.close();check(bool(out),"labels");
    };
    if(direct){
        std::vector<float> x(frame.size());
        std::ofstream file(prefix+".x",std::ios::binary);
        for(int i=0;i<n;i++){
            encode(i);
            for(size_t j=0;j<x.size();++j)x[j]=std::log1p(float(frame[j]));
            file.write((char*)x.data(),x.size()*sizeof(float));
        }
        file.close();check(bool(file),"inputs");labels();return 0;
    }
    void* so=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
    if(!so)throw std::runtime_error(dlerror());
    auto error=symbol<const char*(*)()>(so,"shd_error");
    auto create=symbol<void*(*)(const char*,int,int,int,int,int,uint32_t)>(so,"shd_create");
    auto restore=symbol<int(*)(void*,const float*,size_t)>(so,"shd_restore");
    auto upload=symbol<int(*)(void*,const uint8_t*,const uint8_t*,uint32_t,int)>(so,"shd_upload");
    auto feed=symbol<int(*)(const uint8_t*)>(so,"study_feed");
    auto answer=symbol<int(*)()>(so,"study_answer");
    auto infer=fits?nullptr:symbol<int(*)(void*,int,const uint32_t*,uint32_t,Metric*)>(so,"shd_infer");
    auto epoch=fits?symbol<int(*)(void*,int,const uint32_t*,uint32_t,int,float,Metric*)>(so,"shd_epoch"):nullptr;
    auto hold=replay?symbol<void(*)(int)>(so,"study_hold"):nullptr;
    auto counts=fits?nullptr:symbol<int(*)(uint32_t*)>(so,"study_counts");
    auto features=fits?nullptr:symbol<int(*)(float*)>(so,"study_features");
    int r=fits?0:symbol<int(*)()>(so,"study_regions")();
    int d=fits?0:symbol<int(*)()>(so,"study_width")();
    int hidden=fits?7168:1059840;
    void* handle=create(fits?"full":"full-adaptive",hidden,ticks,fine_features,classes,1,1);
    if(!handle)throw std::runtime_error(error());
    auto weights=read_array<float>(argv[3]);
    std::vector<int> is_a(r);
    if(!fits)for(unsigned j=0;j<fine_features;j++)is_a[j*r/fine_features]=1;
    if(trim){
        check(argc==8&&samples==2264,"trim arguments");
        auto mask=read_array<unsigned char>(argv[7]);
        check(mask.size()==size_t(hidden),"trim size");
        check(!symbol<int(*)(const unsigned char*)>(so,"study_mask")(mask.data()),"trim mask");
    }else if(argc==8&&!census){
        auto head=read_array<float>(argv[7]);
        int off=symbol<int(*)()>(so,"study_offset")();
        check(head.size()==(d+1)*classes&&off+head.size()<=weights.size(),"head shape");
        for(unsigned i=0;i<d*classes;i++)check(!is_a[i%r]||head[i]==0.f,"head leakage");
        std::copy(head.begin(),head.end(),weights.begin()+off);
    }
    if(restore(handle,weights.data(),weights.size()))throw std::runtime_error(error());
    uint8_t dummy=0;
    if(upload(handle,frame.data(),&dummy,1,1))throw std::runtime_error(error());
    if(census)check(!symbol<int(*)()>(so,"study_begin")(),"initialize activity");
    const uint32_t row=0;
    auto request=[&](int i){
        encode(i);
        if(feed(frame.data()))throw std::runtime_error("input H2D");
        Metric m{};
        if(fits?epoch(handle,1,&row,1,0,0.f,&m):infer(handle,1,&row,1,&m))
            throw std::runtime_error(error());
        int pred=answer();
        if(pred<0||pred>=int(classes)||m.samples!=1)throw std::runtime_error("invalid response");
        return pred;
    };
    if(timed)for(int k=0;k<32;k++)request(order[k]); // archived warmup
    std::vector<Report> report(n);
    std::vector<uint32_t> before(d),after(d);
    std::vector<float> feat(d);
    std::vector<unsigned char> activity;
    std::ofstream out,raw;
    std::ifstream reference;
    if(extract){
        out.open(prefix+".x",std::ios::binary);
        if(std::getenv("SAVE_COUNTS"))raw.open(prefix+".counts",std::ios::binary);
    }
    if(census){check(argc==8,"missing reference");reference.open(argv[7],std::ios::binary);}
    if(trim){
        check(std::getenv("STUDY_FULL_COUNTS"),"reference counts");
        reference.open(std::getenv("STUDY_FULL_COUNTS"),std::ios::binary);
    }
    int total=0,self=0,other=0,zero=0,diff=0;
    double elapsed=0;
    for(int pos=0;pos<n;pos++){
        int i=(timed||replay)?order[pos]:pos;
        Report& a=report[i];a.position=pos;
        if(replay)hold(1);
        auto start=Clock::now();
        a.pred=request(i);
        a.us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        elapsed+=a.us;
        total+=a.pred==labels_raw[i];
        if(extract) {
            check(!features(feat.data()),"features");
            out.write((char*)feat.data(),sizeof(float)*d);
            if(raw.is_open()){
                check(!counts(after.data()),"full counts");
                raw.write((char*)after.data(),sizeof(uint32_t)*d);
            }
        }
        if(census||trim){
            check(bool(reference.read((char*)before.data(),d*sizeof(uint32_t))),"missing reference");
            if(training_scan){
                check(samples==8156&&!features(feat.data())&&!std::memcmp(feat.data(),before.data(),d*sizeof(float)),
                      "training scan changed features");
            }else{
                check(!counts(after.data()),"counts");
                if(census)check(after==before,"activity instrument changed output");
                if(trim)for(int k=0;k<d;k++){
                    a.changed+=after[k]!=before[k];
                    a.abs_delta+=std::abs(int(after[k])-int(before[k]));
                }
            }
        }
        if(replay){
            check(!counts(before.data()),"prior counts");
            hold(2);a.self=request(i);
            check(!counts(after.data())&&after==before&&a.self==a.pred,"self replay mismatch");
            hold(1);request(donor[i]);
            hold(2);a.other=request(i);
            hold(3);a.zero=request(i);
            self+=a.self==labels_raw[i];other+=a.other==labels_raw[i];zero+=a.zero==labels_raw[i];
        }
        if(cut) {
            check(!counts(after.data()),"intervention");
            if(!i)before=after;
            for(int k=0;k<d;k++)diff+=!is_a[k%r]&&before[k]!=after[k];
            check(!diff&&a.pred==report[0].pred,"cut output varied");
        }
    }
    if(census){
        activity.resize(hidden);
        check(!symbol<int(*)(unsigned char*)>(so,"study_end")(activity.data()),"cell audit");
        std::ofstream cells(prefix+".cells",std::ios::binary);
        cells.write((char*)activity.data(),hidden);cells.close();check(bool(cells),"cell data");
    }
    if(census||std::getenv("STUDY_GRAPH"))
        symbol<void(*)(const unsigned char*)>(so,"study_graph")(census?activity.data():nullptr);
    if(extract){
        out.close();check(bool(out),"features");
        if(raw.is_open()){raw.close();check(bool(raw),"raw counts");}
        labels();
    }
    std::ofstream log(prefix+".csv");
    log<<"i,position,y,pred";
    if(timed)log<<",us";
    if(trim)log<<",changed_bins,l1";
    if(replay)log<<",self,donor_i,donor_pred,zero_pred";
    log<<"\n"<<std::fixed<<std::setprecision(3);
    for(int i=0;i<n;i++){
        const Report& a=report[i];
        log<<i<<','<<a.position<<','<<labels_raw[i]<<','<<a.pred;
        if(timed)log<<','<<a.us;
        if(trim)log<<','<<a.changed<<','<<a.abs_delta;
        if(replay)log<<','<<a.self<<','<<donor[i]<<','<<a.other<<','<<a.zero;
        log<<'\n';
    }
    log.close();check(bool(log),"result table");
    std::printf("RESULT,%s,%d,%d,%.3f,%d,%d,%d,%d\n",mode.c_str(),n,total,timed?elapsed/n:0,self,other,zero,diff);
    symbol<void(*)(void*)>(so,"shd_destroy")(handle);
    return 0;
} catch(const std::exception& ex){std::fprintf(stderr,"ERROR %s\n",ex.what());return 1;}
