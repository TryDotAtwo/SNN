#include <fstream>
#include <vector>
#include <cassert>
#include <string>
using namespace std;
int main(int argc,char**argv){
 string tag=argv[1];
 ifstream f(tag+".f32le",ios::binary|ios::ate);size_t n=f.tellg();assert(n==17758376);vector<float>a(n/4);
 f.seekg(0);f.read((char*)a.data(),n);assert(f);
 for(int j=2;j<argc;j++){
 string suffix=argv[j];
 ifstream r(tag+"-"+suffix+".w",ios::binary);assert(r);
 r.read((char*)&a[3391488],998*20*4);
 r.read((char*)&a[3391488+49900*20],20*4);assert(r);
 ofstream(tag+"-"+suffix+".f32le",ios::binary).write((char*)a.data(),n);
 }
}
