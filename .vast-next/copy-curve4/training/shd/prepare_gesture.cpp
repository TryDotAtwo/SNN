// Convert the Tonic / Lenz and Shrestha NPY release of IBM DVS Gesture.
// One complete recording per item. No overlapping crops or test voting.
// Dataset release: https://doi.org/10.5281/zenodo.8060604
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs=std::filesystem;
using namespace std;
constexpr int T=100, X=10, Y=7, F=X*Y*2, K=11;
using Pixels=array<uint8_t,T*F>;
struct Stats { uint64_t events=0, cap=0, nonempty=0; };

template<typename A> A number(const char* p) {
    A x;
    memcpy(&x,p,sizeof x);
    return x;
}
Pixels convert(const fs::path& path, Stats& st) {
    ifstream in(path,ios::binary);
    char prefix[12]{};
    in.read(prefix,10);
    if(memcmp(prefix,"\x93NUMPY",6) || prefix[6]<1 || prefix[6]>3)
        throw runtime_error("bad NPY "+path.string());
    if(prefix[6]>1) in.read(prefix+10,2);
    size_t n=prefix[6]==1?number<uint16_t>(prefix+8):number<uint32_t>(prefix+8);
    if(n==0 || n>65536) throw runtime_error("bad header size");
    string h(n,' ');
    in.read(h.data(),n);
    auto pos=h.find("descr");
    if(pos==string::npos || h.find("shape")==string::npos) throw runtime_error(h);
    const auto q=h.find_first_of("'\"",h.find(':',pos)+1);
    auto dtype=h.substr(q+1,3);
    if(dtype[0]!='<' && dtype[0]!='|') throw runtime_error(h);
    int stride=dtype[2]-'0';
    bool column=h.find("True")!=string::npos;
    size_t rows=0, cols=0;
    if(sscanf(h.c_str()+h.find('('),"(%zu, %zu", &rows,&cols)!=2 || rows==0 || cols!=4 ||
        rows>50000000 || (stride!=1 && stride!=2 && stride!=4 && stride!=8)) throw runtime_error(h);
    vector<char> bytes(rows*4*stride);
    if(!in.read(bytes.data(),bytes.size()) || in.peek()!=EOF) throw runtime_error("unexpected NPY payload");
    auto val=[&](size_t i,int j)->int64_t{
        auto p=bytes.data()+(column?j*rows+i:i*4+j)*stride;
        if(dtype[1]=='f') return llround(stride==4?number<float>(p):number<double>(p));
        if(dtype[1]!='i' && dtype[1]!='u') throw runtime_error(h);
        if(stride==4) return dtype[1]=='i'?int64_t(number<int32_t>(p)):int64_t(number<uint32_t>(p));
        if(stride==8) return number<int64_t>(p);
        if(stride==2) return dtype[1]=='i'?number<int16_t>(p):number<uint16_t>(p);
        return number<uint8_t>(p);
    };
    int64_t t0=val(0,3),t1=t0;
    for(size_t i=1;i<rows;++i) {
        int64_t t=val(i,3);
        t0=min(t0,t); t1=max(t1,t);
    }
    if(t0<0 || t1-t0>600000) throw runtime_error("invalid ms "+path.string());
    array<unsigned,T*F> counts{};
    for(size_t i=0;i<rows;++i) {
        const auto x=val(i,0),y=val(i,1),p=val(i,2);
        if(x<0 || x>=128 || y<0 || y>=128 || (p!=0 && p!=1 && p!=-1))
            throw runtime_error("invalid address "+path.string());
        const int k=(val(i,3)-t0)*T/(t1-t0+1);
        ++counts[k*F+(p>0)*X*Y+(y*Y/128)*X+x*X/128];
    }
    st.events+=rows;
    Pixels out;
    for(size_t i=0;i<counts.size();++i) {
        long v=lround(sqrt(double(counts[i])));
        st.cap+=v>255;
        st.nonempty+=v>0;
        out[i]=uint8_t(min(255L,v));
    }
    return out;
}
set<string> write_split(const fs::path& base,bool train) {
    auto src=base/(train?"ibmGestureTrain":"ibmGestureTest");
    string split=train?"train":"test";
    vector<fs::path> files;
    for(auto& f:fs::recursive_directory_iterator(src))
        if(f.is_regular_file() && f.path().extension()==".npy") files.push_back(f.path());
    sort(files.begin(),files.end());
    if(files.empty()) throw runtime_error("empty split");
    array<unsigned,K> per_class{};
    vector<uint8_t> labels;
    set<string> users;
    ofstream ids(base/(split+".tsv"));
    for(auto& f:files) {
        int label=stoi(f.stem().string());
        if(label<0 || label>=K) throw runtime_error("label "+f.string());
        ++per_class[label];labels.push_back(label);
        auto name=f.parent_path().filename().string();
        users.insert(name.substr(0,name.find('_')));
        ids<<labels.size()-1<<'\t'<<f.lexically_relative(src).string()<<'\t'<<label<<'\n';
    }
    if(*min_element(per_class.begin(),per_class.end())==0) throw runtime_error("missing class");
    auto file=base/(split+".bin");
    ofstream out(file.string()+".part",ios::binary);
    out.exceptions(ios::failbit|ios::badbit);
    uint32_t dims[]{uint32_t(files.size()),T,F,K};
    out.write("SHDBIN01",8);
    out.write(reinterpret_cast<const char*>(dims),sizeof dims);
    out.write(reinterpret_cast<const char*>(labels.data()),labels.size());
    Stats st;
    for(const auto& f:files) {
        auto r=convert(f,st);
        out.write(reinterpret_cast<const char*>(r.data()),r.size());
    }
    out.close();fs::rename(file.string()+".part",file);
    cout<<split<<" samples="<<files.size()<<" users="<<users.size()<<" events="<<st.events
        <<" occupied="<<st.nonempty<<" clipped_bins="<<st.cap<<" classes=";
    for(auto x:per_class) cout<<" "<<x;
    cout<<endl;
    return users;
}
int main(int argc,char** argv) try {
    if(argc!=3) throw runtime_error("usage: prepare_gesture DATA train|test");
    fs::path dir=argv[1];
    const string split=argv[2];
    if(split=="train") {
        auto train=write_split(dir,true);
        ofstream out(dir/"train.users");
        for(const auto& user:train) out<<user<<'\n';
    } else if(split=="test") {
        ifstream in(dir/"train.users");
        set<string> train;
        for(string user;in>>user;) train.insert(user);
        if(train.empty()) throw runtime_error("missing training users");
        for(const auto& user:write_split(dir,false))
            if(train.count(user)) throw runtime_error("overlap "+user);
    } else throw runtime_error("invalid split");
    return 0;
} catch(const exception& e) {cerr<<e.what()<<endl; return 1;}
