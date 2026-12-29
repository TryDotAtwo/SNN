#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <vector>
int main(int argc,char**argv){
 if(argc!=4)return 1;
 FILE*f=fopen(argv[1],"rb");if(!f)return 2;
 fseek(f,0,SEEK_END);long n=ftell(f)/4; rewind(f);
 std::vector<float> v(n);if(n<552*6144||fread(v.data(),4,n,f)!=n)return 3;
 fclose(f);
 int k=atoi(argv[2]);long links=0,rows=0;
 for(int w=0;w<552;w++)for(int b=0;b<3;b++)for(int i=0;i<32;i++){
  float*r=&v[6144*w+1024*b+32*i];int order[32];std::iota(order,order+32,0);
  std::stable_sort(order,order+32,[&](int a,int b){return fabs(r[a])>fabs(r[b]);});
  int best=(i+1)%32;
  for(int j:order)if(j!=i&&r[j]!=0){best=j;break;}
  int d=0;
  for(int a=0;a<32;a++){
    int j=order[a];bool on=k==-2?fabs(r[j])>=1.f/512:k==-1?(fabs(r[j])>=1.f/2048||j==best):a<k;
    d+=on;r[j]=on?copysignf(1.f/1024,r[j]):0;
  }
  links+=d*(b==2?12:24);rows+=(d!=0)*(b==2?12:24);
 }
 printf("%s,%d,%ld,%ld\n",argv[1],k,links,rows);
 f=fopen(argv[3],"wb");return !f||fwrite(v.data(),4,n,f)!=n||fclose(f);
}
