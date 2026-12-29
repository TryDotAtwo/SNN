#include <fstream>
#include <iostream>
#include <cassert>
#include <vector>
#include <string>
#include <cmath>
using namespace std;
// Leave the gate matrix, appended after the product features, unchanged.
int main(int argc,char** argv){
    assert(argc==2);
    int C=stoi(argv[1]);
    constexpr int R=998,B=140,D=49900,S=552*6144;
    ifstream f("out/full/weights.f32le",ios::binary|ios::ate);
    auto n=f.tellg();assert(n>4*(S+C*(D+1)));
    vector<float> w(size_t(n)/4);f.seekg(0);f.read((char*)w.data(),n);assert(f);
    for(string k:{"aligned","rest","linear","products","nocuda","notensor","nolocal"}){
        auto a=w;
        for(int c=0;c<C;c++){
            for(int r=0;r<R+B*B;r++){
                int b=(r*B+R-1)/R;
                bool selected=r>=R|| (b<B&&b*R/B==r);
                if((k=="aligned"&&!selected)||(k=="rest"&&selected)||
                   (k=="linear"&&r>=R)||(k=="products"&&r<R))a[S+c*D+r]=0;
            }
        }
        for(int i=0;i<S;i++){
            int j=i%6144;
            if((j<3072&&(k=="notensor"||k=="nolocal"))||
               (((j>=4608&&j<5376)||j>=5760)&&(k=="nocuda"||k=="nolocal")))a[i]=0;
        }
        ofstream o(k+".f32le",ios::binary);o.write((char*)a.data(),n);assert(o);
    }
}
