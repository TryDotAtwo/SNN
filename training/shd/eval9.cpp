#include <iostream>
#include <algorithm>
#include <fstream>
#include <cassert>
using namespace std;
int main(){
unsigned char y[2264];ifstream("speech/test.bin",ios::binary).seekg(24).read((char*)y,2264);
int pred[2264],base[2264];
for(string k:{"full","far","tensor","cuda","local","all","core","gate","both","raw"}){
ifstream f("panel/"+k+".bin",ios::binary);float z[20];unsigned i;fill_n(pred,2264,-1);
while(f.read((char*)&i,4)&&f.read((char*)z,80)){assert(i<2264);pred[i]=max_element(z,z+20)-z;}
int a=0,b=0,c=0,d=0,e=0;
for(i=0;i<2264;i++){assert(pred[i]>=0&&y[i]<20);if(k=="full")base[i]=pred[i];
a+=pred[i]==y[i];b+=pred[i]==y[(i+1137)%2264];c+=pred[i]!=base[i];d+=pred[i]==y[i]&&base[i]!=y[i];e+=base[i]==y[i]&&pred[i]!=y[i];}
cout<<k<<" "<<a<<" "<<b<<" "<<c<<" "<<d<<" "<<e<<endl;}}
