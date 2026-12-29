#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>
#include <fstream>
#include <iostream>
#include <numeric>
using namespace std;
int main(int argc,char** argv){
    constexpr int offset=3391488+998+39200;
    for(int j=1;j<argc;j++){
        string k=argv[j];
        ifstream f(k+".f32le",ios::binary|ios::ate);assert(f);
        size_t n=f.tellg();f.seekg(0);vector<float>a(n/4);
        f.read((char*)a.data(),n);assert(f);
        auto q=a.begin()+offset;double m=accumulate(q,q+140,0.)/140;
        double var=0;for(int i=0;i<140;i++)var+=(q[i]-m)*(q[i]-m);
        cout<<k<<","<<*min_element(q,q+140)<<","<<m<<","<<*max_element(q,q+140)<<","<<sqrt(var/140)<<endl;
        if(k=="regional"){
            rotate(q,q+71,q+140);
            ofstream("rotate.f32le",ios::binary).write((char*)a.data(),n);
            fill_n(q,140,float(m));
            ofstream("mean.f32le",ios::binary).write((char*)a.data(),n);
        }
        if(k=="clip"){
            fill_n(q,140,.5f);
            ofstream("fixed.f32le",ios::binary).write((char*)a.data(),n);
        }
    }
}
