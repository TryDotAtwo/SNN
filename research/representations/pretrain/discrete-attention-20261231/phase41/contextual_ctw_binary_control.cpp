#include "predictive_dfa_lib.hpp"
#include <sys/resource.h>
Graph graphread(string p,Bay const&B){ifstream f(p,ios::binary);vector<uint8_t>w((istreambuf_iterator<char>(f)),{});assert(string(w.begin(),w.begin()+4)=="PDA1");int n=w[4]|w[5]<<8;assert(n==B.wire.size()&&equal(B.wire.begin(),B.wire.end(),w.begin()+6));size_t j=6+n;int S=w[j++];Graph G{vector<array<uint8_t,256>>(S)};for(auto&v:G.f){int d=w[j++],r=w[j++];v.fill(d);for(int i=0;i<r;i++){int a=w[j++],b=w[j++];v[a]=b;}}assert(j==w.size()&&pack(G,B)==w);return G;}
struct Node{vector<pair<uint16_t,uint32_t>>child,counts;uint32_t n=0;int depth=0;};
struct Forest{vector<Node>t;int S,D;Forest(int s,int d):t(s),S(s),D(d){}
 void observe(int i,int y){auto&r=t[i];r.n++;for(auto&[c,n]:r.counts)if(c==y){n++;return;}r.counts.push_back({(uint16_t)y,1});}
 int sub(int i,int x){for(auto[k,v]:t[i].child)if(k==x)return v;int d=t[i].depth+1;int v=t.size();t.push_back(Node{});t[v].depth=d;t[i].child.push_back({(uint16_t)x,(uint32_t)v});return v;}
 void row(Graph const&G){int s=0;for(int k=0;k<T;k++){int y=x[k].y,i=s;observe(i,y);for(int d=1;d<=D;d++){int z=k>=d?x[k-d].y:256;i=sub(i,z);observe(i,y);}s=G.f[s][y];}}
};
long double addlog(long double a,long double b){long double z=max(a,b);return z+log2l(1+exp2l(min(a,b)-z));}
void run(Graph const&G,int D){auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};Forest F(G.f.size(),D);F.row(G);double setup=sec();vector<long double>w(F.t.size());size_t child=0,count=0,cap=F.t.capacity()*sizeof(Node);
 long double lg05=lgammal(.5L),lg128=lgammal(128.L),log2e=1/logl(2.L);
 for(size_t i=F.t.size();i--;){auto&r=F.t[i];array<uint32_t,510>hist{};for(auto[k,n]:r.counts){int h=1;for(int j=7;j>=0;j--){int b=(k>>j)&1;hist[2*(h-1)+b]+=n;h=2*h+b;}}
 long double p=0;for(int j=0;j<255;j++){uint32_t a=hist[2*j],b=hist[2*j+1];if(a+b)p+=(lgammal(.5L+a)+lgammal(.5L+b)-2*lg05-lgammal(1.L+a+b));}p*=log2e;child+=r.child.size();count+=r.counts.size();cap+=(r.child.capacity()+r.counts.capacity())*sizeof(pair<uint16_t,uint32_t>);
  if(r.depth==D)w[i]=p;else{long double q=0;for(auto[k,j]:r.child)q+=w[j];w[i]=addlog(p,q)-1;}
 }
 long double loss=0;for(size_t i=0;i<G.f.size();i++)loss-=w[i];struct rusage r;getrusage(RUSAGE_SELF,&r);cout<<setprecision(15)<<"{\"states\":"<<G.f.size()<<",\"depth\":"<<D<<",\"bytes\":"<<T<<",\"bits_display\":"<<double(loss)<<",\"bpb_display\":"<<double(loss/T)<<",\"nodes\":"<<F.t.size()<<",\"child_edges\":"<<child<<",\"symbol_count_records\":"<<count<<",\"allocated_node_and_vector_payload_bytes\":"<<cap<<",\"evidence_array_bytes\":"<<w.size()*sizeof(long double)<<",\"count_seconds\":"<<setup<<",\"complete_seconds\":"<<sec()<<",\"rss_kib\":"<<r.ru_maxrss<<"}"<<endl;
}
int main(int argc,char**argv){assert(argc==5);readEvents(argv[1]);auto B=readBay(argv[2]);auto G=graphread(argv[3],B);int D=stoi(argv[4]);assert(D>=0);run(off(),D);run(G,D);}
