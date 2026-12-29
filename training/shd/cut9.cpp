#include <fstream>
#include <vector>
#include <iostream>
#include <cassert>
using namespace std;
int main(){
ifstream f("orig/out/full/weights.f32le",ios::binary|ios::ate);
int n=f.tellg()/4;vector<float> v(n);f.seekg(0);f.read((char*)v.data(),4*n);
int gain=552*6144+49901*20+13248*2+3*998;
cout<<n<<" "<<gain<<" "<<v.at(gain)<<endl;
for(string k:{"far","tensor","cuda","local","all"}){
auto a=v;
if(k=="far"||k=="all")for(int i=gain;i<gain+998;i++){assert(a[i]>=.125&&a[i]<=4);a[i]=0;}
for(int i=0;i<552*6144;i++){
int j=i%6144;
if((j<3072&&(k=="tensor"||k=="local"||k=="all"))||(((j>=4608&&j<5376)||j>=5760)&&(k=="cuda"||k=="local"||k=="all")))a[i]=0;
}
ofstream(k+".f32le",ios::binary).write((char*)a.data(),4*n);
}
}
