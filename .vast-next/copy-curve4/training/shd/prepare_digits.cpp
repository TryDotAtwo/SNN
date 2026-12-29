// Standalone real-event conversion. Run in the split directory with HDF5 C++.
#include <H5Cpp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using namespace std;
constexpr int T=100,F=140;
struct Clip {string source; int label;};
using Counts = array<unsigned,T*F>;
struct Stats {uint64_t spikes=0, occupied=0, units=0;};
vector<Clip> vision(const string& split) {
    array<vector<string>,10> digits;
    for(auto& x:fs::recursive_directory_iterator(split+"_raw")) {
        const auto& p=x.path();
        if(!x.is_regular_file() || p.extension()!=".bin" || p.filename().string().front()=='.') continue;
        string digit=p.parent_path().filename().string();
        if(digit.size()!=1 || digit[0]<'0' || digit[0]>'9') continue;
        digits[digit[0]-'0'].push_back(p.string());
    }
    vector<Clip> all;
    mt19937 rng(1);
    for(int k=0;k<10;++k) {
        auto& files=digits[k];
        sort(files.begin(),files.end());
        if(split=="train") {
            if(files.size()<500) throw runtime_error("missing N-MNIST class "+to_string(k));
            shuffle(files.begin(),files.end(),rng);
            files.resize(500);
            sort(files.begin(),files.end());
        }
        for(auto& f:files) all.push_back({f,k});
    }
    if(split=="test" && all.size()!=10000) throw runtime_error("N-MNIST test size "+to_string(all.size()));
    return all;
}
void camera(const string& file,Counts& b,Stats& st) {
    ifstream in(file,ios::binary);
    uint8_t e[5]; int overflow=0;
    struct Event{int t,f;};
    vector<Event> events;
    int tmax=0,tmin=INT32_MAX;
    while(in.read(reinterpret_cast<char*>(e),5)) {
        if(e[1]==240) {overflow+=8192;continue;}
        if(e[0]>=34 || e[1]>=34) throw runtime_error("pixel "+file);
        int t=((e[2]&127)<<16)+(e[3]<<8)+e[4]+overflow;
        tmax=max(t,tmax);tmin=min(t,tmin);
        events.push_back({t,(e[2]>>7)*70+(e[1]*7/34)*10+e[0]*10/34});
    }
    if(!in.eof() || in.gcount()) throw runtime_error("truncated record "+file);
    for(auto e:events) ++b[(e.t-tmin)*T/(tmax-tmin+1)*F+e.f];
    st.spikes+=events.size();
}
vector<Clip> single_digits(H5::H5File& db,const string& split) {
    auto labels=db.openDataSet(split+"_labels");
    size_t n=labels.getSpace().getSimpleExtentNpoints();
    auto dtype=labels.getStrType();
    vector<string> names;
    if(dtype.isVariableStr()) {
        vector<char*> raw(n);labels.read(raw.data(),dtype);
        for(auto s:raw) {names.emplace_back(s);H5free_memory(s);}
    } else {
        vector<char> raw(n*dtype.getSize());labels.read(raw.data(),dtype);
        for(size_t i=0;i<n;++i) {
            string id(raw.data()+i*dtype.getSize(),dtype.getSize());
            names.emplace_back(id.c_str());
        }
    }
    vector<Clip> all;
    for(auto& id:names) {
        auto target=id.substr(id.rfind('-')+1);
        if(target.size()!=1)continue;
        auto k=string("o123456789z").find(target);
        if(k==string::npos) throw runtime_error("unknown digit "+id);
        all.push_back({id,int(k)});
    }
    return all;
}
void cochlea(H5::H5File& db,const string& split,const string& id,Counts& b,Stats& st) {
    auto x=db.openDataSet(split+"_addresses/"+id);
    auto t=db.openDataSet(split+"_timestamps/"+id);
    auto n=t.getSpace().getSimpleExtentNpoints();
    if(n<=0 || x.getSpace().getSimpleExtentNpoints()!=n) throw runtime_error("bad cochlea sample "+id);
    vector<int> channels(n); vector<double> times(n);
    x.read(channels.data(),H5::PredType::NATIVE_INT);
    t.read(times.data(),H5::PredType::NATIVE_DOUBLE);
    auto mm=minmax_element(times.begin(),times.end());
    const double length=max(1e-9,*mm.second-*mm.first);
    array<unsigned,T*64> raw{};
    for(size_t i=0;i<times.size();++i) {
        if(unsigned(channels[i])>=64 || !isfinite(times[i])) throw runtime_error("channel or time "+id);
        int tick=min(T-1,int((times[i]-*mm.first)*T/length));
        ++raw[tick*64+channels[i]];
    }
    for(int t0=0;t0<T;++t0) for(int f=0;f<F;++f)
        b[t0*F+f]=raw[t0*64+f*64/F];
    st.spikes+=n;
}
void write(const string& split,H5::H5File* db) {
    const auto files=db?single_digits(*db,split):vision(split);
    const uint32_t K=db?11:10;
    ofstream out(split+".bin.part",ios::binary),meta(split+".tsv");
    out.exceptions(ios::failbit|ios::badbit);
    uint32_t dims[]{uint32_t(files.size()),T,F,K};
    out.write("SHDBIN01",8);out.write(reinterpret_cast<const char*>(dims),sizeof dims);
    vector<int> labels(K);
    for(auto& f:files) {out.put(char(f.label));++labels[f.label];meta<<f.source<<'\t'<<f.label<<'\n';}
    if(*min_element(labels.begin(),labels.end())==0) throw runtime_error("missing digit");
    Stats stats;
    for(auto& f:files) {
        Counts b{};
        if(db)cochlea(*db,split,f.source,b,stats);else camera(f.source,b,stats);
        array<uint8_t,T*F> pix;
        for(size_t i=0;i<b.size();++i) {
            pix[i]=uint8_t(min(255L,lround(sqrt(double(b[i])))));
            stats.units+=pix[i];stats.occupied+=pix[i]>0;
        }
        out.write(reinterpret_cast<const char*>(pix.data()),pix.size());
    }
    out.close();fs::rename(split+".bin.part",split+".bin");
    cout<<"split="<<split<<" samples="<<files.size()<<" events="<<stats.spikes<<" occupied="<<stats.occupied
        <<" encoded_units="<<stats.units<<" classes=";
    for(auto n:labels)cout<<' '<<n;
    cout<<endl;
}
int main(int argc,char**argv) try {
    if(argc!=2)throw runtime_error("specify task");
    H5::Exception::dontPrint();
    if(string(argv[1])=="ntid") {
        H5::H5File db("ntid.hdf5",H5F_ACC_RDONLY);
        write("train",&db);write("test",&db);
    } else if(string(argv[1])=="nmnist"){
        write("train",nullptr);write("test",nullptr);
    } else throw runtime_error("unknown dataset");
    return 0;
} catch(H5::Exception& e) {e.printErrorStack();return 1;}
catch(exception& e) {cerr<<e.what()<<endl;return 1;}
