// Causal PPM-C with exclusion; compact arena and exact deterministic fallback.
// The code model is finite-order PPM, not a claim about all compression.
#include <bits/stdc++.h>
#include <sys/resource.h>
using namespace std;using U=uint32_t;
struct Rec{U a,b,c;};static_assert(sizeof(Rec)==12);
struct PPM{
 vector<Rec> r;U used=2;int D;uint64_t dropped=0;
 PPM(size_t cap,int d):r(cap/sizeof(Rec)),D(d){assert(r.size()>2&&r.size()<=UINT32_MAX);}
 U alloc(Rec v){if(used>=r.size())return 0;r[used]=v;return used++;}
 U getchild(U p,int y,bool make){
  for(U k=r[p].a;k;k=r[k].a)if(r[k].c==(U)y)return r[k].b;
  if(!make||used+2>r.size())return 0;U c=alloc({0,0,0}),k=alloc({r[p].a,c,(U)y});r[p].a=k;return c;
 }
 void update(U p,int y){for(U k=r[p].b;k;k=r[k].a)if(r[k].c==(U)y){r[k].b++;r[p].c++;return;}
  U k=alloc({r[p].b,1,(U)y});if(k){r[p].b=k;r[p].c++;}else dropped++;
 }
 vector<U> path(const vector<uint8_t>&v,size_t t,bool make){vector<U>P{1};for(int j=1;j<=D&&j<=t;j++){U k=getchild(P.back(),v[t-j],make);if(!k)break;P.push_back(k);}return P;}
 // Every output probability is product of positive rational escape factors.
 double logp(const vector<U>&P,int y){
  array<bool,256>excluded{};int av=256;double lp=0;
  for(int i=(int)P.size()-1;i>=0;i--){U p=P[i],n=0,d=0,c=0;for(U k=r[p].b;k;k=r[k].a)if(!excluded[r[k].c]){n+=r[k].b;d++;if(r[k].c==(U)y)c=r[k].b;}
   if(!d)continue;if(c)return lp+log2((double)c)-log2((double)n+(d==av?0:d));
   assert(d<av);lp+=log2((double)d)-log2((double)n+d);
   for(U k=r[p].b;k;k=r[k].a)if(!excluded[r[k].c]){excluded[r[k].c]=true;av--;}
  }
  assert(av>0&&!excluded[y]);return lp-log2((double)av);
 }
 void observe(const vector<uint8_t>&v,size_t t){U p=1;update(p,v[t]);for(int j=1;j<=D&&j<=t;j++){U k=getchild(p,v[t-j],true);if(!k){dropped++;break;}p=k;update(p,v[t]);}}
};
int main(int argc,char**argv){ifstream f(argv[1],ios::binary);vector<uint8_t>v((istreambuf_iterator<char>(f)),{});if(v.empty())return 2;int D=stoi(argv[2]);size_t cap=stoull(argv[3]);auto t0=chrono::steady_clock::now();PPM M(cap,D);long double bits=0;int checks=0;for(size_t t=0;t<v.size();t++){auto P=M.path(v,t,false);if(argc>4&&t<256){double sum=0;for(int y=0;y<256;y++)sum+=exp2(M.logp(P,y));assert(abs(sum-1)<1e-12);checks++;}bits-=M.logp(P,v[t]);M.observe(v,t);}double sec=chrono::duration<double>(chrono::steady_clock::now()-t0).count();struct rusage z;getrusage(RUSAGE_SELF,&z);cout<<setprecision(15)<<"{\"order\":"<<D<<",\"cap_bytes\":"<<M.r.size()*sizeof(Rec)<<",\"used_bytes\":"<<M.used*sizeof(Rec)<<",\"dropped\":"<<M.dropped<<",\"bytes\":"<<v.size()<<",\"bits\":"<<(double)bits<<",\"bpb\":"<<(double)bits/v.size()<<",\"complete_sec\":"<<sec<<",\"rss_kib\":"<<z.ru_maxrss<<",\"normalization_checks\":"<<checks<<"}\n";}
