#include <cstdio>
#include <cmath>
#include <cstdlib>
int main(int n,char**v){
 if(n<3)return 1;
 float init[19600]={};
 for(int p=2;p<n;p++){
  FILE*f=fopen(v[p],"rb");if(!f||fseek(f,4*atol(v[1]),SEEK_SET))return 2;
  int plus=0,minus=0,diff=0;double scale=0;
  for(int j=0;j<19600;j++){
   float x; if(fread(&x,4,1,f)!=1)return 3;
   x*=64; if(p==2)init[j]=x;
   auto tr=[](float a){return int(a>=.125f)-int(a<=-.125f);};
   plus+=tr(x)>0;minus+=tr(x)<0;diff+=tr(x)!=tr(init[j]);scale+=fabs(x);
  }
  printf("%s plus=%d minus=%d zero=%d changed=%d absavg=%.6f\n",v[p],plus,minus,19600-plus-minus,diff,scale/19600);fclose(f);
 }
}
