// Exact dyadic, train-only bit-state structure search. C++20, standalone.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>
#include <cassert>
using namespace std; using Clock=chrono::steady_clock;
struct Cnt{uint32_t n0,n1;};
const int NC=65535; const int DOC=256;
double L0[256],L1[256];
double loss(Cnt c,int q){return c.n0*L0[q]+c.n1*L1[q];}
int optimal(Cnt c){uint64_t n=uint64_t(c.n0)+c.n1;
 if(!n)return 128;
 int a=clamp<int>((uint64_t(c.n1)*256)/n,1,255), b=clamp(a+1,1,255);
 return loss(c,a)<=loss(c,b)?a:b;}
struct Row{uint8_t B,M,G,p; bool operator==(const Row&)const=default;};
struct Lag{uint16_t d;uint8_t m;bool operator==(const Lag&)const=default;};
struct Model{uint8_t mode=0; vector<Row> R; vector<Lag> L; int bits()const{return mode==1?R.size():mode==2?L.size():mode==3?8:0;}
 int depth()const{return mode==1?4*R.size():mode==2?3*L.size():0;}};
struct Record{uint16_t c;uint8_t z,q;};
struct Result{double loss,objective;vector<Record> rows;};
int par(int x){return popcount((unsigned)x)&1;}
vector<uint8_t> readall(const string&s){ifstream f(s,ios::binary); if(!f)throw runtime_error("read");return vector<uint8_t>(istreambuf_iterator<char>(f),{});}
template<class T> void put(ofstream&o,T x,int n){for(int j=0;j<n;j++)o.put(char((uint64_t(x)>>(8*j))&255));}
unsigned get(ifstream&i,int n){unsigned x=0;for(int j=0;j<n;j++){int v=i.get();if(v<0)throw runtime_error("truncated checkpoint");x|=unsigned(v)<<(8*j);}return x;}
struct Data {
 vector<uint8_t> raw; vector<array<uint16_t,8>> ctx; vector<array<uint8_t,8>> y; vector<Cnt> cnt;
 Data(vector<uint8_t>x):raw(move(x)),ctx(raw.size()),y(raw.size()),cnt(NC) {
  int p=256;for(size_t i=0;i<raw.size();i++){
   if(i%DOC==0)p=256;
   int h=1;for(int b=0;b<8;b++){int t=(raw[i]>>(7-b))&1,c=p*255+h-1;ctx[i][b]=c;y[i][b]=t;
    if(t)cnt[c].n1++;else cnt[c].n0++;
    h=h*2+t;}
   p=raw[i];
  }
 }
};
struct Base {
 array<uint8_t,255> q0{}; vector<uint8_t> q1;vector<pair<uint16_t,uint8_t>> rows;double nll=0;
 int bytes()const{return 4+2+255+4+3*rows.size()+4;}
 Base():q1(NC){}
 Base(const Data&d):q1(NC){
  array<Cnt,255> cnt{};for(int c=0;c<NC;c++){cnt[c%255].n0+=d.cnt[c].n0;cnt[c%255].n1+=d.cnt[c].n1;}
  for(int j=0;j<255;j++)q0[j]=optimal(cnt[j]);
  for(int c=0;c<NC;c++){int q=q0[c%255],b=optimal(d.cnt[c]);if(loss(d.cnt[c],q)-loss(d.cnt[c],b)>24){q=b;rows.push_back({uint16_t(c),uint8_t(q)});}q1[c]=q;nll+=loss(d.cnt[c],q);}
 }
};
vector<uint8_t> states(const Model&m,const vector<uint8_t>&x){
 vector<uint8_t> z(x.size());
 if(m.mode==0)return z;
 if(m.mode==3){for(size_t i=0;i<x.size();i++)if(i%DOC>=2)z[i]=x[i-2];return z;}
 if(m.mode==2){for(size_t i=0;i<x.size();i++)for(int j=0;j<m.bits();j++){auto l=m.L[j];if(i%DOC>=l.d)z[i]|=par(l.m&x[i-l.d])<<j;}return z;}
 int r=m.bits(),K=1<<r;
 vector<uint8_t> T(size_t(K)*256);
 for(int u=0;u<K;u++)for(int x=0;x<256;x++){int v=0;for(int j=0;j<r;j++){
  const auto a=m.R[j];v|=(par(a.B&x)^par(a.M&u)^((par(a.G&x)^a.p)&((u>>j)&1)))<<j;}
  T[(u<<8)|x]=v;
 }
 int u=0;for(size_t i=0;i<x.size();i++){if(i%DOC==0)u=0; z[i]=u;u=T[(u<<8)|x[i]];}return z;
}
struct Evaluator{
 const Data&d;const Base&b;vector<uint64_t> counts;vector<uint32_t> touch;
 uint64_t calls=0,byte_updates=0;size_t max_counts=0,max_touched=0;
 Evaluator(const Data &d,const Base&b):d(d),b(b){}
 Result eval(const Model&m,bool save=false){
  calls++;byte_updates+=d.raw.size();int r=m.bits(),K=1<<r;
  if(m.mode==0)return {b.nll,b.nll+8*b.bytes(),{}};
  size_t need=NC*size_t(K);if(counts.size()<need)counts.resize(need);
  assert(touch.empty());auto z=states(m,d.raw);
  for(size_t i=0;i<d.raw.size();i++){for(int k=0;k<8;k++){
    uint32_t key=(uint32_t(d.ctx[i][k])<<r)|z[i];
    if(counts[key]==0)touch.push_back(key);
    counts[key]+=d.y[i][k]?(1ULL<<32):1;
  }}
  max_counts=max(max_counts,counts.size());max_touched=max(max_touched,touch.size());
  double tot=b.nll;size_t nrows=0;vector<Record> rows;
  for(uint32_t key:touch){uint64_t cc=counts[key];counts[key]=0;Cnt c{uint32_t(cc),uint32_t(cc>>32)};int ix=key>>r,q=optimal(c);
   double gain=loss(c,b.q1[ix])-loss(c,q);
   if(gain>32){tot-=gain;nrows++;if(save)rows.push_back({uint16_t(ix),uint8_t(key&(K-1)),uint8_t(q)});}
  }
  touch.clear();return {tot,tot+8*(b.bytes()+m.depth()+4*nrows),move(rows)};
 }
};
void writecp(const string&path,const Base&b,const Model&m,const Result&s){
 ofstream o(path,ios::binary);o.write("SBN1",4);put(o,m.mode,1);put(o,m.bits(),1);
 if(m.mode==1)for(auto a:m.R){put(o,a.B,1);put(o,a.M,1);put(o,a.G,1);put(o,a.p,1);}
 if(m.mode==2)for(auto a:m.L){put(o,a.d,2);put(o,a.m,1);}
 for(auto q:b.q0)put(o,q,1);
 put(o,b.rows.size(),4);for(auto [c,q]:b.rows){put(o,c,2);put(o,q,1);}
 vector<Record> rows=s.rows;sort(rows.begin(),rows.end(),[](auto a,auto b){return tie(a.c,a.z)<tie(b.c,b.z);});
 put(o,rows.size(),4);for(auto a:rows){put(o,a.c,2);put(o,a.z,1);put(o,a.q,1);}
}
tuple<Base,Model,vector<Record>> loadcp(const string&path){
 ifstream i(path,ios::binary);char h[4];i.read(h,4);if(string(h,4)!="SBN1")throw runtime_error("magic");
 Model m;m.mode=get(i,1);int r=get(i,1);if(r>8)throw runtime_error("state bits");
 if(m.mode==1)for(int j=0;j<r;j++)m.R.push_back({(uint8_t)get(i,1),(uint8_t)get(i,1),(uint8_t)get(i,1),(uint8_t)get(i,1)});
 if(m.mode==2)for(int j=0;j<r;j++)m.L.push_back({(uint16_t)get(i,2),(uint8_t)get(i,1)});
 if(m.bits()!=r)throw runtime_error("bits");
 Base b;for(auto &q:b.q0)q=get(i,1);
 for(int c=0;c<NC;c++)b.q1[c]=b.q0[c%255];
 uint32_t n=get(i,4);for(uint32_t j=0;j<n;j++){uint16_t c=get(i,2);uint8_t q=get(i,1);b.rows.push_back({c,q});b.q1[c]=q;}
 vector<Record> rows;n=get(i,4);for(uint32_t j=0;j<n;j++)rows.push_back({(uint16_t)get(i,2),(uint8_t)get(i,1),(uint8_t)get(i,1)});
 if(i.peek()!=EOF)throw runtime_error("trailing bytes");
 return {b,m,rows};
}
string desc(const Model&m){string s;for(auto a:m.R)s+=" ["+to_string(a.B)+","+to_string(a.M)+","+to_string(a.G)+","+to_string(a.p)+"]";for(auto a:m.L)s+=" ["+to_string(a.d)+","+to_string(a.m)+"]";return s;}
pair<Model,Result> search(Evaluator&e,int mode,double seconds){
 auto start=Clock::now(); auto secs=[&](){return chrono::duration<double>(Clock::now()-start).count();};
 Model incumbent;incumbent.mode=mode;
 Result best=e.eval(Model{},false); bool timed=false;int accept=0;
 uint64_t call0=e.calls;
 while(incumbent.bits()<8){
  Model winner=incumbent;Result wr=best;bool complete=true;auto propose=[&](const Model &m){
   if(secs()>=seconds){complete=false;timed=true;return;}auto rr=e.eval(m,false);
   if(rr.objective<wr.objective){winner=m;wr=rr;}
  };
  if(mode==1){int r=incumbent.bits();
   for(int input=0;input<8+r&&complete;input++){
    uint8_t B=input<8?(1<<input):0,M=input>=8?(1<<(input-8)):0;
    for(int gate=-1;gate<8&&complete;gate++)for(int p=0;p<2&&complete;p++){
     // every constant or signed single raw-coordinate retention at birth.
     Model m=incumbent;m.R.push_back({B,M,(uint8_t)(gate<0?0:(1<<gate)),(uint8_t)p});propose(m);
    }
   }
  }else{
   for(int lag=2;lag<=9&&complete;lag++)for(int j=0;j<8&&complete;j++){Model m=incumbent;m.L.push_back({(uint16_t)lag,(uint8_t)(1<<j)});propose(m);}
  }
  if(wr.objective>=best.objective)break;
  incumbent=winner;best=wr;accept++;
  cerr<<"ACCEPT birth mode="<<mode<<" bits="<<incumbent.bits()<<" nll="<<best.loss<<" mdl="<<best.objective<<" seconds="<<secs()<<desc(incumbent)<<"\n";
  if(timed)break;
  // exact coordinate descent on all shared transition/feature parameters.
  for(;;){winner=incumbent;wr=best;complete=true;
   if(mode==1){for(int j=0;j<incumbent.bits()&&complete;j++){
    for(int q=0;q<8&&complete;q++){auto m=incumbent;m.R[j].B^=1<<q;propose(m);}
    for(int q=0;q<incumbent.bits()&&complete;q++)if(q!=j){auto m=incumbent;m.R[j].M^=1<<q;propose(m);}
    for(int q=0;q<8&&complete;q++){auto m=incumbent;m.R[j].G^=1<<q;propose(m);}
    if(complete){auto m=incumbent;m.R[j].p^=1;propose(m);}
   }}else{
    for(int j=0;j<incumbent.bits()&&complete;j++){
     for(int q=0;q<8&&complete;q++){auto m=incumbent;m.L[j].m^=1<<q;propose(m);}
     for(int lag=2;lag<=9&&complete;lag++)if(lag!=incumbent.L[j].d){auto m=incumbent;m.L[j].d=lag;propose(m);}
    }
   }
   if(wr.objective>=best.objective)break;
   incumbent=winner;best=wr;accept++;
   cerr<<"ACCEPT edit mode="<<mode<<" bits="<<incumbent.bits()<<" nll="<<best.loss<<" mdl="<<best.objective<<" seconds="<<secs()<<desc(incumbent)<<"\n";
   if(timed)break;
  }
  if(timed)break;
 }
 if(incumbent.bits()==0)incumbent.mode=0;
 Result out=e.eval(incumbent,true);
 cout<<"FIT "<<mode<<" "<<incumbent.bits()<<" "<<out.loss<<" "<<out.objective<<" "<<out.rows.size()<<" "<<secs()<<" "<<(e.calls-call0)<<" "<<accept<<" "<<timed<<desc(incumbent)<<"\n";
 return {incumbent,move(out)};
}
double evaluate(const string&cp,const Data&d){
 auto t=Clock::now();auto [b,m,r]=loadcp(cp);auto z=states(m,d.raw);int K=1<<m.bits();
 vector<uint8_t> rr(NC*size_t(K));for(auto a:r)rr[(uint32_t(a.c)<<m.bits())|a.z]=a.q;
 double nll=0;uint64_t used=0;
 for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){auto c=d.ctx[i][j];int q=rr[(uint32_t(c)<<m.bits())|z[i]];used+=(q!=0);if(!q)q=b.q1[c];nll+=d.y[i][j]?L1[q]:L0[q];}
 double sec=chrono::duration<double>(Clock::now()-t).count();
 cout<<"EVAL "<<cp<<" "<<d.raw.size()<<" "<<nll<<" "<<nll/d.raw.size()<<" "<<used<<" "<<sec<<"\n";return nll;
}
int main(int ac,char**av){
 if(ac<4)return 1;cout.precision(17);cerr.precision(12);
 for(int j=1;j<256;j++){L1[j]=-log2(j/256.0);L0[j]=-log2((256-j)/256.0);}
 auto d=Data(readall(av[2]));string cmd=av[1];
 if(cmd=="basefit"){auto t=Clock::now();Base b(d);Evaluator e(d,b);Model nul;auto a=e.eval(nul,true);writecp(av[3],b,nul,a);cout<<"BASEFIT "<<b.bytes()<<" "<<a.loss<<" "<<chrono::duration<double>(Clock::now()-t).count()<<"\n";}else if(cmd=="train"){if(ac!=5)return 2;string prefix=av[3];double seconds=stod(av[4]);auto t=Clock::now();Base b(d);Evaluator e(d,b);
  Model nul;auto a=e.eval(nul,true);writecp(prefix+"-base.bin",b,nul,a);
  cout<<"BASE "<<a.loss<<" "<<a.objective<<" "<<b.bytes()<<" "<<b.rows.size()<<"\n";
  {auto [m,r]=search(e,1,seconds);writecp(prefix+"-recurrent.bin",b,m,r);}
  {auto [m,r]=search(e,2,seconds);writecp(prefix+"-lag.bin",b,m,r);}
  Model m;m.mode=3;auto full=e.eval(m,true);writecp(prefix+"-full-lag.bin",b,m,full);
  cout<<"FULLLAG "<<full.loss<<" "<<full.objective<<" "<<full.rows.size()<<"\n";
  cout<<"TOTAL "<<e.calls<<" "<<e.byte_updates<<" "<<e.max_counts<<" "<<e.max_touched<<" "<<chrono::duration<double>(Clock::now()-t).count()<<"\n";
 }else if(cmd=="eval"){for(int j=3;j<ac;j++)evaluate(av[j],d);} else return 3;
}
