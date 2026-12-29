#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <cblas.h>
#include <lapacke.h>
using namespace std;
constexpr int C=20,R=998,B=140,D=49900,N=8156,M=2264,H=N+M;
struct Row{float z[R],x[R],u[B];};
vector<Row> rows(H);
vector<int> y(H),tr,va,te,aligned,other,all;
vector<float> raw(H*B);
void data(string k,int start,int n){
 ifstream f("speech/"+k+".bin",ios::binary);
 f.seekg(24);for(int i=0;i<n;i++){y[i+start]=f.get();assert(y[i+start]<20&&y[i+start]>=0);}
 for(int i=start;i<start+n;i++)for(int t=0;t<100;t++)for(int b=0;b<B;b++)raw[i*B+b]+=f.get()*.01;
 assert(f);
}
void split(){
 uint64_t s=20261203;
 for(int c=0;c<C;c++){
 vector<int> a;for(int i=0;i<N;i++)if(y[i]==c)a.push_back(i);
 for(int j=int(a.size())-1;j>0;j--){
 uint64_t v=(s+=0x9e3779b97f4a7c15ULL);
 v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;v=(v^(v>>27))*0x94d049bb133111ebULL;
 swap(a[j],a[(v^(v>>31))%(j+1)]);}
 int h=(a.size()+5)/10;va.insert(va.end(),a.begin(),a.begin()+h);tr.insert(tr.end(),a.begin()+h,a.end());
 }
 for(int i=N;i<H;i++)te.push_back(i);
 assert(tr.size()==7340&&va.size()==816);
 for(int j=0;j<B;j++)aligned.push_back(j*R/B);
 for(int j=0;j<R;j++){all.push_back(j);if(!binary_search(aligned.begin(),aligned.end(),j))other.push_back(j);}
}
void readstates(string k,int off,int n){
 ifstream f(k+".bin",ios::binary);int i;vector<int> seen(n);
 while(f.read((char*)&i,4)){assert(i>=0&&i<n&&!seen[i]++);f.read((char*)&rows[i+off],sizeof(Row));assert(f);}
 assert(accumulate(seen.begin(),seen.end(),0)==n);
}
float acc(const vector<float>& logits,const vector<int>& ids){
 int ok=0;for(int i:ids){auto p=logits.begin()+C*i;ok+=max_element(p,p+C)-p==y[i];}
 return ok*100.f/ids.size();
}
void ridge(string m,string name,const vector<int>& cols){
 int p=cols.size(),n=tr.size();vector<float>a(H*p),target(n*C),means(p),inv(p),corr(p*p),rhs(p*C),out(H*C),prior(C);
 for(int i=0;i<H;i++)for(int j=0;j<p;j++){
 int r=cols[j];a[i*p+j]=name=="raw"?raw[i*B+j]:name=="gate"?rows[i].u[j]:name[0]=='x'?rows[i].x[r]:rows[i].z[r];}
 for(int j=0;j<p;j++){
 double z=0,w=0;for(int i:tr){double v=a[i*p+j];z+=v;w+=v*v;}
 means[j]=z/n;inv[j]=1./sqrt(max(1.e-6,w/n-z*z/n/n));
 for(int i=0;i<H;i++)a[i*p+j]=(a[i*p+j]-means[j])*inv[j];}
 vector<float> train(n*p);
 for(int i=0;i<n;i++){copy_n(&a[tr[i]*p],p,&train[i*p]);target[i*C+y[tr[i]]]=1;prior[y[tr[i]]]+=1.f/n;}
 cblas_ssyrk(CblasRowMajor,CblasLower,CblasTrans,p,n,1,train.data(),p,0,corr.data(),p);
 cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,p,C,n,1,train.data(),p,target.data(),C,0,rhs.data(),C);
 float best=-1,lambda=0;vector<float> saved;
 for(float l:{.001f,.01f,.1f,1.f,10.f}){
 auto g=corr,b=rhs;for(int j=0;j<p;j++)g[j*p+j]+=n*l;
 int info=LAPACKE_sposv(LAPACK_ROW_MAJOR,'L',p,C,g.data(),p,b.data(),C);assert(!info);
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,C,p,1,a.data(),p,b.data(),C,0,out.data(),C);
 for(int i=0;i<N*C;i++)out[i]+=prior[i%C];
 float score=acc(out,va);if(score>best){best=score;saved=b;lambda=l;}}
 vector<float> weights(C*(R+1));
 for(int c=0;c<C;c++){weights[C*R+c]=prior[c];for(int j=0;j<p;j++){
 float q=saved[j*C+c]*inv[j];weights[c*R+cols[j]]=q;weights[C*R+c]-=q*means[j];}}
 ofstream(m+"-"+name+".w",ios::binary).write((char*)weights.data(),4*weights.size());
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,M,C,p,1,&a[N*p],p,saved.data(),C,0,&out[N*C],C);
 for(int i=N*C;i<H*C;i++)out[i]+=prior[i%C];
 cout<<m<<","<<name<<","<<p<<","<<lambda<<","<<best<<","<<acc(out,te)<<endl;
}
void importance(string m){
 ifstream f(m+".f32le",ios::binary); f.seekg(4*3391488);
 vector<float>w((D+1)*C),z(H*R),a(H*B),out(H*C),mean(R),s(B*B),q(H*B),loss(R);
 f.read((char*)w.data(),4*w.size());assert(f);
 for(int i=0;i<H;i++)copy_n(rows[i].z,R,&z[i*R]);
 for(int i:tr)for(int j=0;j<R;j++)mean[j]+=z[i*R+j]/tr.size();
 auto predict=[&](){
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,H,C,R,1,z.data(),R,w.data(),D,0,out.data(),C);
 for(int i=0;i<H;i++)for(int j=0;j<B;j++)a[i*B+j]=z[i*R+aligned[j]];
 for(int c=0;c<C;c++){
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,H,B,B,1,a.data(),B,&w[c*D+R],B,0,q.data(),B);
 for(int i=0;i<H;i++)out[i*C+c]+=w[D*C+c]+cblas_sdot(B,&q[i*B],1,&a[i*B],1);
 }};
 predict();
 cout<<m<<",original,998,0,"<<acc(out,va)<<","<<acc(out,te)<<endl;
 vector<int> rival(N);for(int i:tr){
 int c=y[i],d=c?0:1;for(int j=0;j<C;j++)if(j!=c&&out[i*C+j]>out[i*C+d])d=j;
 rival[i]=d;
 for(int r=0;r<R;r++)loss[r]+=(z[i*R+r]-mean[r])*(w[c*D+r]-w[d*D+r])/tr.size();
 }
 for(int c=0;c<C;c++){
 float* t=&w[c*D+R];
 for(int j=0;j<B;j++)for(int k=0;k<B;k++)s[j*B+k]=t[j*B+k]+t[k*B+j];
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,B,B,1,a.data(),B,s.data(),B,0,q.data(),B);
 for(int i:tr)if(c==y[i]||c==rival[i])for(int j=0;j<B;j++){
 int r=aligned[j];float delta=z[i*R+r]-mean[r];
 loss[r]+=(c==y[i]?1.f:-1.f)*delta*(q[i*B+j]-delta*t[j*B+j])/tr.size();
 }}
 auto order=all;sort(order.begin(),order.end(),[&](int i,int j){return loss[i]>loss[j];});
 ofstream stats(m+"-channels.csv");stats<<"region,band,margin_drop,mean\n";
 for(int r:order){int j=(r*B+R-1)/R;stats<<r<<","<<(j<B&&aligned[j]==r?j:-1)<<","<<loss[r]<<","<<mean[r]<<"\n";}
 for(int p:{16,64,140,256,512})for(int keep:{0,1}){
 for(int i=0;i<H;i++)for(int j=0;j<R;j++){int r=order[j];z[i*R+r]=((j<p)==bool(keep))?rows[i].z[r]:mean[r];}
 predict();cout<<m<<","<<(keep?"keep":"remove")<<","<<p<<",0,"<<acc(out,va)<<","<<acc(out,te)<<endl;
 }
}
int main(){
 data("train",0,N);data("test",N,M);split();
 cout<<"model,signal,p,lambda,val,test"<<endl;
 ridge("control","raw",aligned);
 for(string m:{"shared","regional"}){
 readstates(m+"-train",0,N);readstates(m+"-test",N,M);
 importance(m);ridge(m,"gate",aligned);
 for(string k:{"x","z"}){
 ridge(m,k+"140",aligned);ridge(m,k+"858",other);ridge(m,k+"998",all);
 }
 }
}
