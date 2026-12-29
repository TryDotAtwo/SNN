#define main original_main13
#include "analyze13.cpp"
#undef main
int main(){
 data("train",0,N);data("test",N,M);split();
 for(string m:{"shared","regional"}){
 readstates(m+"-train",0,N);readstates(m+"-test",N,M);
 for(auto &row:rows)for(int r:other)row.z[r]=row.x[r];
 auto sub=aligned;
 for(int j=0;j<512;j++){
 sub.push_back(other[(j*331)%858]);
 if(j==7||j==31||j==127||j==255||j==511)ridge(m,"sub"+to_string(j+1),sub);
 }
 }
}
