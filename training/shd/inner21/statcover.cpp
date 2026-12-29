#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
using namespace std;
constexpr int P=6144*552,H=998020,M=13248,L=P+H+2*M,E=L+3992+140+1656,N=E+17802;
vector<float> read21(const char* name){
 FILE*f=fopen(name,"rb");vector<float> x(N);
 if(!f||fread(x.data(),4,N,f)!=N||getc(f)!=EOF)exit(4);
 fclose(f);return x;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 bool tern=atoi(argv[3]);
 auto a=read21(argv[1]),b=read21(argv[2]);
 auto changes=[&](int start,int n){int c=0;for(int i=start;i<start+n;i++)c+=a[i]!=b[i];return c;};
 long pos=0,neg=0,links=0,covered=0,masters=0,biases=0;
 for(int w=0;w<552;w++){
  int base=w*6144;
  masters+=changes(base,3072);biases+=changes(base+3072,1536)+changes(base+5376,384);
  for(int f=0;f<3;f++)for(int lane=0;lane<32;lane++){
   int degree=0;int best=(lane+1)%32;float peak=0.f;
   for(int j=0;j<32;j++)if(j!=lane){
      float u=fabsf(b[base+1024*f+lane*32+j]);if(u>peak){peak=u;best=j;}
   }
   for(int j=0;j<32;j++){
    float x=b[base+1024*f+lane*32+j];
    bool on=tern?(fabs(x)>=1.f/2048||j==best):fabs(x)>0x1p-25f;
    degree+=on;pos+=on&&!signbit(x);neg+=on&&signbit(x);
   }
   links+=degree*(f==2?12:24);covered+=(degree>0)*(f==2?12:24);
  }
 }
 printf("master=%ld positive=%ld negative=%ld zero=%ld active_links=%ld cells_with_input=%ld bias=%ld\n",masters,pos,neg,3072L*552-pos-neg,links,covered,biases);
 int r[3]={},diff=0;auto q=[](float x){return (x>=.5f)-(x<=-.5f);};
 for(int i=E;i<N;i++){r[1+q(b[i])]++;diff+=q(a[i])!=q(b[i]);}
 printf("head=%d threshold=%d leak=%d dynamics=%d input=%d route_master=%d route_codes_changed=%d routes_neg_zero_pos=%d,%d,%d\n",changes(P,H),changes(P+H,M),changes(P+H+M,M),changes(L,3992),changes(L+3992,140),changes(E,17802),diff,r[0],r[1],r[2]);
}
