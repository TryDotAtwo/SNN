#include <bits/stdc++.h>
#include "mast_data.hpp"
int main(){
 auto&m=mast();
 for(auto&v:m.rows){
  std::vector<double>d;double error=0,repeat=0,cross=0,sq=0,check=0;
  int still=0,all=0,frames=0;
  for(size_t i=0;i<v.size();i++){
   auto a=v[i].a;int same=0;
   for(int j=0;j<4;j++){
    double step=a[16+j]-a[20+j];d.push_back(fabs(step));same+=step==0;error+=fabs(step);
    if(i&&v[i].id==v[i-1].id){
     auto b=v[i-1].a;double prev=b[16+j]-b[20+j];
     check+=fabs(a[20+j]-b[16+j]);cross+=step*prev;sq+=prev*prev;
    }
   }
   still+=same;all+=same==4;frames++;
  }
  sort(d.begin(),d.end());printf("frames %d still %.6f all4 %.6f abs_delta median %.3f p90 %.3f p99 %.3f max %.3f lag1 %.6f alignment %.6f\n",frames,still/double(d.size()),all/double(frames),d[d.size()/2],d[d.size()*9/10],d[d.size()*99/100],d.back(),cross/sq,check);
 }
}
