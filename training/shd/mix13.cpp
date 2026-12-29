#define main original_main13
#include "analyze13.cpp"
#undef main
int main(){
 data("train",0,N);data("test",N,M);split();
 for(string m:{"shared","regional"}){
 readstates(m+"-train",0,N);readstates(m+"-test",N,M);
 for(auto &row:rows)for(int r:other)row.z[r]=row.x[r];
 ridge(m,"blend",all);
 }
}
