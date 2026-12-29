struct Quality{
 double r2[2],rmse[2],acc,f1,exact;
 double score()const{return rmse[0];}
};
Quality quality(const std::vector<float>&x,const std::vector<float>&y){
 Quality q={};double tp=0,den=0;
 for(int b=0;b<2;b++){
  double sum=0,sq=0,se=0,num=0;
  for(size_t j=0;j<y.size()/K;j++){
   bool ok=true;
   for(int k=b?(task==3?11:K/2):0;k<K;k++){
    double a=x[j*(D+K)+D+k],p=y[j*K+k];
#ifndef SHD_MAST
    if(a<0)continue;
#endif
    sum+=a;sq+=a*a;se+=(a-p)*(a-p);num++;
    if(!b){
     ok&=(a>=.5)==(p>=.5);
     q.acc+=(a>=.5)==(p>=.5);
     tp+=(a>=.5)&&(p>=.5);den+=(a>=.5)+(p>=.5);
    }
   }
   if(!b)q.exact+=ok;
  }
  if(!std::isfinite(se)||num==0)throw std::runtime_error("invalid loss");
  q.r2[b]=1-se/(sq-sum*sum/num);q.rmse[b]=sqrt(se/num);
  if(!b){q.acc/=num;q.exact/=y.size()/K;q.f1=2*tp/den;}
 }
 return q;
}

#include <cstdio>
void probe(const std::vector<float>&x,const std::vector<float>&y){
 int n=y.size()/K;
 double cross=0,xx=0,yy=0,end=0,ex=0,ey=0;
 for(int k=task==3?10:0;k<K;k++){
  double a=0,b=0;
  for(int i=0;i<n;i++){a+=x[i*(D+K)+D+k];b+=y[i*K+k];}
  for(int i=0;i<n;i++){
   double u=x[i*(D+K)+D+k]-a/n,v=y[i*K+k]-b/n;
   cross+=u*v;xx+=u*u;yy+=v*v;
   if(k>=(task==3?11:K/2)){end+=u*v;ex+=u*u;ey+=v*v;}
  }
 }
 double majority=0,rank=0,diff=0;
 if(task==3)for(int i=0;i<n;i++){
  auto u=x.data()+i*(D+K);
  int ones=0;
  for(int k=0;k<chaos::load;k++)ones+=int(u[2*k+1]);
  for(int k=10;k<12;k++)majority+=((2*ones>chaos::load)==(u[D+k]>0));
  if(u[D+10]!=u[D+11]){
   double gap=(u[D+10]-u[D+11])*(y[i*K+10]-y[i*K+11]);
   rank+=gap>0?1:gap==0?.5:0;diff++;
  }
 }
 std::printf("%.7f,%.7f,%.7f,%.7f,%.7f,%.7f\n",cross/std::sqrt(xx*yy+1e-30),(2*cross-yy)/xx,end/std::sqrt(ex*ey+1e-30),(2*end-ey)/ex,majority/(2*n),diff?rank/diff:0);
}
