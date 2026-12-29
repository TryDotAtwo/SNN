#define main original_main13
#include "analyze13.cpp"
#undef main
int main(int argc,char** argv){
 data("train",0,N);data("test",N,M);split();
 string m=argv[1];readstates(m+"-train",0,N);readstates(m+"-test",N,M);
 ridge(m,"x998",all);ridge(m,"z140",aligned);
 for(auto &row:rows)for(int r:other)row.z[r]=row.x[r];
 ridge(m,"blend",all);
}
