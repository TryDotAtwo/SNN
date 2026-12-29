#pragma once
#include <random>
#include <algorithm>
#include <vector>
#include <cmath>
namespace chaos {
#ifdef SHD_LONG
constexpr int K=46;
#else
constexpr int K=12;
#endif
constexpr int D=16,H=32,T=2*(4+K),Ntrain=256,Ntest=256,Nval=64,Batch=8,Epochs=16;
int task,load;
#ifdef SHD_MAST
#include "mast_data.hpp"
#endif
struct Ring {
 int n;
 explicit Ring(int size):n(size){}
 std::vector<float> data(int seed,int count){
#ifdef SHD_MAST
  return mast().data(seed,count,n);
#endif
#ifdef SHD_RECALL
  if(task!=3||(load!=4&&load!=12))throw std::runtime_error("recall load");
  std::mt19937 gen(83155+seed);
  std::vector<float> out(n*count*(D+K));
  for(int i=0;i<n*count;i++){
    auto x=out.data()+i*(D+K);
    for(int j=0;j<K;j++){
      auto bit=gen()&1u;
      x[D+j]=j<load?float(bit):x[D+j%load];
      x[j]=x[D+j]*(.9f+.0001f*(gen()%1000));
    }
  }
  return out;
#else
  std::mt19937 g(83155+seed),dict(789);
  float bank[16][K];
  for(auto &row:bank){
    std::mt19937 extra(347u + unsigned(&row-bank)); float z=0;
    std::normal_distribution<float> noise;
    for(float &a:row){
     z=.82f*z+.57f*noise((&a-row)<12?dict:extra);
     a=task==1? .5f+.45f*std::tanh(z):float(((&a-row)<12?dict:extra)()%4==0);
    }
  }
  std::vector<float> v(n*count*(D+K));
  for(int i=0;i<n*count;i++){
    float* x=v.data()+i*(D+K);
    if(task<=2){
      int code=(g()%load)*(load==4?5:1);
      for(int j=0;j<4;j++) x[j]=((code>>j)&1)?(.9f+.1f*(g()%1000)/1000.f):0;
      std::copy_n(bank[code],K,x+D);
    }else{
      std::fill_n(x,D,.5f);
      std::fill_n(x+D,K,-1.f);
      int keys[]={0,1,2,3,4,5};
      std::shuffle(keys,keys+6,g);
      for(int j=0;j<load;j++){
        x[2*j]=.1f+.16f*keys[j];x[2*j+1]=float(g()%2);
      }
      int a=g()%load,b=(a+1+g()%(load-1))%load;
      x[14]=x[2*a];x[15]=x[2*b];
      x[D+10]=x[2*a+1];x[D+11]=x[2*b+1];
    }
  }
  return v;
#endif
 }
};
}


