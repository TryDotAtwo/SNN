#include <zip.h>
#include <blosc.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <cmath>
using namespace std;
using J=nlohmann::json;
struct Shot{
 zip_t* z;
 string root;
 J meta;
 string get(string path){
  path=root+path;zip_stat_t st;
  if(zip_stat(z,path.c_str(),0,&st))throw runtime_error("missing "+path);
  string s(st.size,0);auto f=zip_fopen(z,path.c_str(),0);
  if(!f||zip_fread(f,s.data(),s.size())!=(long)s.size())throw runtime_error("read "+path);
  zip_fclose(f);return s;
 }
 Shot(string p):z(zip_open(p.c_str(),ZIP_RDONLY,nullptr)){
  if(!z)throw runtime_error("incomplete");
  root=zip_get_name(z,0,0);root.resize(root.find('/')+1);
  meta=J::parse(get(".zmetadata")).at("metadata");
 }
 ~Shot(){zip_close(z);}

 vector<double> arr(string path){
  auto a=meta.at(path+"/.zarray");
  if(a["shape"]!=a["chunks"]||a["order"]!="C"||a["compressor"]["id"]!="blosc")throw runtime_error(path+" layout");
  int n=1;for(int d:a["shape"])n*=d;
  auto s=get(path+(a["shape"].size()==1?"/0":"/0.0"));
  vector<double> v(n);
  if(a["dtype"]=="<f8"){
   if(blosc_decompress(s.data(),v.data(),8*n)!=8*n)throw runtime_error("decode");
  }else if(a["dtype"]=="<f4"){
   vector<float> f(n);if(blosc_decompress(s.data(),f.data(),4*n)!=4*n)throw runtime_error("decode");
   copy(f.begin(),f.end(),v.begin());
  }else throw runtime_error("dtype");
  return v;
 }
};

int main(int argc,char**argv){
 blosc_init();
 for(int a=1;a<argc;a++)try{
  Shot s(argv[a]);auto t=s.arr("pf_active/time"),c=s.arr("pf_active/coil_current"),v=s.arr("pf_active/coil_voltage"),sol=s.arr("pf_active/solenoid_current");
  auto rt=s.arr("pulse_schedule/time"),ref=s.arr("pulse_schedule/i_plasma"),dens=s.arr("pulse_schedule/n_e_line");
  auto it=s.arr("summary/time"),ip=s.arr("summary/ip");
  int n=t.size();
  if(n<101||v.size()!=4*n||c.size()!=10*n||sol.size()!=n||ref.size()!=rt.size()||dens.size()!=rt.size()||ip.size()!=it.size()||!is_sorted(it.begin(),it.end())||!is_sorted(rt.begin(),rt.end()))throw runtime_error("shape");
  vector<array<float,24>> rows;
  for(int j=4;j<n-1;j++){
   if(abs(t[j+1]-t[j]-.00025)>1e-6)continue;
   int k=upper_bound(rt.begin(),rt.end(),t[j])-rt.begin()-1,m=upper_bound(it.begin(),it.end(),t[j])-it.begin()-1;
   if(k<0||m<4||t[j]-rt[k]>.0003||t[j]-it[m]>.0003)continue;
   array<float,24> r{};
   for(int l=0;l<10;l++)r[l]=c[n*l+j];
   r[10]=sol[j];r[11]=ip[m];r[12]=ref[k];r[13]=dens[k];r[14]=ip[m]-ip[m-4];r[15]=sol[j]-sol[j-4];
   for(int l=0;l<4;l++){r[16+l]=v[n*l+j+1];r[20+l]=v[n*l+j];}
   if(all_of(r.begin(),r.end(),[](float x){return isfinite(x)&&abs(x)<1e30;}))rows.push_back(r);
  }
  cerr<<s.root<<" "<<rows.size()<<" dt "<<t[1]-t[0]<<"\n";
  if(rows.size()<100)continue;
  int shot=stoi(s.root);
  for(auto&r:rows){cout.write((char*)&shot,4);cout.write((char*)r.data(),96);}
 }catch(exception&e){cerr<<argv[a]<<" "<<e.what()<<"\n";}
}
