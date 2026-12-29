#include "memory_series.hpp"
#include <stdexcept>
using namespace chaos;
#include "memory_quality.hpp"
#include <cstdio>
int main(){
 using namespace chaos;
 for(int code:{104,116,204,216,302,306}){
  task=code/100;chaos::load=code%100;
  if(K>12&&task>1)continue;
  Ring r(62);
  auto tr=r.data(1,Ntrain),te=r.data(201,Ntest);
  std::vector<float> p(62*Ntest*K);
  for(int k=0;k<K;k++){
   double avg=0;
   for(int i=0;i<62*Ntrain;i++)avg+=tr[i*(D+K)+D+k];
   for(int i=0;i<62*Ntest;i++)p[i*K+k]=task==3?.5:avg/(62*Ntrain);
  }
  auto q=quality(te,p);
  printf("%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",K,code,q.r2[0],q.r2[1],q.acc,q.f1,q.exact);
 }
}
