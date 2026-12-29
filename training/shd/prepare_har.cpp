// UCI HAR inertial data. One active tuning channel for each axis at each tick.
// No estimates from the test or validation recordings are used by the encoder.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
constexpr unsigned T=100,F=140,K=6;
set<int> convert(const string& split, unsigned count) {
    string dir="UCI HAR Dataset/"+split+"/", suffix="_"+split+".txt";
    ifstream targets(dir+"y"+suffix),subjects(dir+"subject"+suffix);
    vector<char> labels;
    set<int> who;
    ofstream meta(split+".tsv");
    ofstream val;
    if(split=="train")val.open("valid.ids");
    unsigned nval=0;
    for(unsigned i=0;i<count;++i){
        int y,id;
        if(!(targets>>y && subjects>>id) || y<1 || y>int(K))throw runtime_error("HAR labels");
        labels.push_back(char(y-1));who.insert(id);
        meta<<i<<'\t'<<id<<'\t'<<y-1<<'\n';
        if(split=="train" && (id==1 || id==3)) {val<<i<<'\n';++nval;}
    }
    const array<string,9> sensors={"body_acc_x","body_acc_y","body_acc_z","body_gyro_x","body_gyro_y","body_gyro_z","total_acc_x","total_acc_y","total_acc_z"};
    array<ifstream,9> data;
    for(int i=0;i<9;++i)data[i].open(dir+"Inertial Signals/"+sensors[i]+suffix);
    ofstream out(split+".bin.part",ios::binary);out.exceptions(ios::failbit|ios::badbit);
    uint32_t dims[]={count,T,F,K};
    out.write("SHDBIN01",8);out.write(reinterpret_cast<const char*>(dims),sizeof dims);
    out.write(labels.data(),labels.size());
    for(unsigned i=0;i<count;++i){
        array<char,F*T> frames{};
        for(int s=0;s<9;++s){
            float window[128];
            for(auto& v:window)if(!(data[s]>>v) || !isfinite(v))throw runtime_error("bad HAR window");
            // Cover body acceleration, gyroscope and total acceleration at fixed scales.
            float scale=s<3 ? 0.12f : (s<6 ? 0.32f : 0.22f);
            for(unsigned t=0;t<T;++t){
                const float v=window[(2*t+1)*128/(2*T)];
                int level=clamp(int(round(v/scale)),-7,7)+7;
                frames[t*F+s*15+level]=1;
            }
        }
        out.write(frames.data(),frames.size());
    }
    out.close(); if(rename((split+".bin.part").c_str(),(split+".bin").c_str()))throw runtime_error("HAR rename");
    cout<<split<<" windows="<<count<<" valid="<<nval<<" pulses="<<count*T*9<<" subjects=";
    for(int id:who)cout<<' '<<id;
    cout<<endl;
    return who;
}
int main() try {
    auto train=convert("train",7352);
    if(!train.count(1)||!train.count(3))throw runtime_error("missing validation subjects");
    for(int id:convert("test",2947))if(train.count(id))throw runtime_error("overlapping subjects");
    return 0;
} catch(exception& e){cerr<<e.what()<<endl;return 1;}
