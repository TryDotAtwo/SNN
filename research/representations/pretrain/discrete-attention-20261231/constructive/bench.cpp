// C++17, single-threaded benchmark. stdin is arbitrary byte corpus; argument is framing length.
// No GPU performance inference. Accepted moves depend on objective only, never backend or timing.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
using Byte=uint8_t; using N=int64_t; using Clock=chrono::steady_clock;
double now(){return chrono::duration<double>(Clock::now().time_since_epoch()).count();}
struct Input{
 vector<Byte> raw; size_t W,T; int d=0; array<int,256> freq{},part{},live{};
 Input(const vector<Byte>& a,size_t w):raw(a),W(w),T(((raw.size()-1)/W)*W){
  if(!T)throw runtime_error("no complete windows");
  array<N,256> f{};
  for(size_t t=0;t<T;t++){++f[raw[t+1]]; live[raw[t]]=1;}
  d=int(max_element(f.begin(),f.end())-f.begin());
 }
 vector<int> candidates() const {
  array<int,256> sizes{}; for(int k=0;k<256;k++)if(live[k])++sizes[part[k]];
  vector<int> out;for(int k=0;k<256;k++)if(live[k]&&sizes[part[k]]>1)out.push_back(k);
  return out;
 }
};
struct Result{N base=0; vector<N> gain; bool operator==(const Result&o)const{return base==o.base&&gain==o.gain;}};
N replay(const Input& z,size_t beg,size_t end,int B,int a){
 vector<Byte> cell(B+1);N hits=0;const Byte *x=z.raw.data();const int *bank=z.part.data();
 for(size_t lo=beg;lo<end;lo+=z.W){
  fill(cell.begin(),cell.end(),z.d); hits+=(z.d==x[lo+1]);
  for(size_t t=lo+1;t<lo+z.W;t++){
   int p=x[t-1],q=x[t];
   cell[p==a?B:bank[p]]=Byte(q);
   hits+=cell[q==a?B:bank[q]]==x[t+1];
  }
 }
 return hits;
}
Result scalar(const Input&z,size_t beg,size_t end,int B,const vector<int>&a){
 Result r;r.base=replay(z,beg,end,B,-1);for(int key:a)r.gain.push_back(replay(z,beg,end,B,key)-r.base);return r;
}
Result bulk(const Input& z,size_t beg,size_t end,int B,const vector<int>&a){
 const int K=a.size(),stride=K+1; Result out;
 // Column K simultaneously evaluates the unmodified model.
 vector<Byte> store(B*stride),newslot(stride);
 // 32-bit counters are exact inside one complete window; reduce to 64-bit across windows.
 if(z.W>UINT32_MAX)throw runtime_error("window too long for bulk counter");
 vector<uint32_t> local(stride);vector<N> totals(stride);
 array<int,256> ci;ci.fill(-1);for(int h=0;h<K;h++)ci[a[h]]=h;
 const Byte*x=z.raw.data(); const int* bank=z.part.data();
 for(size_t lo=beg;lo<end;lo+=z.W){
  fill(store.begin(),store.end(),z.d);fill(newslot.begin(),newslot.end(),z.d);
  fill(local.begin(),local.end(),int(z.d==x[lo+1]));
  for(size_t t=lo+1;t<lo+z.W;t++){
   int p=x[t-1],q=x[t],y=x[t+1],u=ci[p],v=ci[q];Byte*wr=&store[bank[p]*stride];
   Byte prev=u<0?0:wr[u]; fill(wr,wr+stride,Byte(q));
   if(u>=0){wr[u]=prev;newslot[u]=Byte(q);}
   const Byte*rd=&store[bank[q]*stride];
   for(int n=0;n<stride;n++)local[n]+=(rd[n]==y);
   if(v>=0) local[v]+=int(newslot[v]==y)-int(rd[v]==y);
  }
  for(int n=0;n<stride;n++) totals[n]+=local[n];
 }
 out.base=totals[K];for(int n=0;n<K;n++)out.gain.push_back(totals[n]-out.base);return out;
}
Result sparse(const Input&z,size_t beg,size_t end,int B,const vector<int>&a){
 vector<Byte> val(B),before(B);vector<int16_t> who(B);array<Byte,256> own;
 array<N,256> g{};Result out;const Byte*x=z.raw.data();const int*bank=z.part.data();
 for(size_t lo=beg;lo<end;lo+=z.W){
  fill(val.begin(),val.end(),z.d);fill(before.begin(),before.end(),z.d);fill(who.begin(),who.end(),-1);
  own.fill(z.d);out.base+=z.d==x[lo+1];
  for(size_t t=lo+1;t<lo+z.W;t++){
   int p=x[t-1],q=x[t],y=x[t+1],bp=bank[p],b=bank[q];
   if(who[bp]!=p){before[bp]=val[bp];who[bp]=p;}
   val[bp]=own[p]=Byte(q);
   int old=(val[b]==y);out.base+=old;
   g[q]+=int(own[q]==y)-old;
   if(who[b]>=0&&who[b]!=q)g[who[b]]+=int(before[b]==y)-old;
  }
 }
 for(int key:a)out.gain.push_back(g[key]);return out;
}
using Scorer=Result(*)(const Input&,size_t,size_t,int,const vector<int>&);
Scorer const impls[]={scalar,bulk,sparse}; const char* names[]={"replay","bulk","sparse","auto"};
struct Stage{int selected=-1;size_t K=0;N base=0,gain=0;int chosen=-1;double prep=0,sel=0,score=0,apply=0;array<double,3> pilot{};vector<N> all;};
struct Run{double prep=0,finaltime=0,tot=0;N finalcorrect=0;vector<Stage> stages;};
Run run(const vector<Byte>&raw,size_t W,int m){
 double begin=now();Input z(raw,W);Run ret;ret.prep=now()-begin;int B=1;
 // The contract is to test the *next* update as well as the first, so two actual decisions.
 for(int step=0;step<2;step++){
  Stage s;double ts=now();auto a=z.candidates();s.prep=now()-ts;s.K=a.size();if(a.empty())break;
  Result res;s.selected=m;ts=now();
  if(m==3 && z.T>W){
   // Calibrate on one true atomic input sequence, charging all timings and conversions.
   // Pilot results are reused, not added three times. No validation or outcome-based selector.
   array<Result,3> small; for(int j=0;j<3;j++){double t=now();small[j]=impls[j](z,0,W,B,a);s.pilot[j]=now()-t;}
   if(!(small[0]==small[1]&&small[1]==small[2]))throw runtime_error("pilot mismatch");
   s.selected=int(min_element(s.pilot.begin(),s.pilot.end())-s.pilot.begin());
   s.sel=now()-ts;ts=now();res=impls[s.selected](z,W,z.T,B,a);
   res.base+=small[0].base;for(size_t h=0;h<a.size();h++)res.gain[h]+=small[0].gain[h];
  }else{if(m==3)s.selected=2;res=impls[s.selected](z,0,z.T,B,a);}
  s.score=now()-ts;s.base=res.base;s.all=res.gain;ts=now();
  auto best=max_element(res.gain.begin(),res.gain.end());
  if(*best>0){s.chosen=a[best-res.gain.begin()];s.gain=*best;z.part[s.chosen]=B++;}
  s.apply=now()-ts;ret.stages.push_back(s);if(s.chosen<0)break;
 }
 double ft=now();ret.finalcorrect=replay(z,0,z.T,B,-1);ret.finaltime=now()-ft;ret.tot=now()-begin;
 return ret;
}
void print(const Run&r,int m,int rep){
 printf("{\"method\":\"%s\",\"rep\":%d,\"total_s\":%.9g,\"input_conversion_and_scan_s\":%.9g,\"final_replay_s\":%.9g,\"final_correct\":%lld,\"stages\":[",names[m],rep,r.tot,r.prep,r.finaltime,(long long)r.finalcorrect);
 for(size_t i=0;i<r.stages.size();i++){const auto&s=r.stages[i];if(i)printf(",");
 printf("{\"K\":%zu,\"base\":%lld,\"edit\":%d,\"gain\":%lld,\"backend\":\"%s\",\"build_candidates_s\":%.9g,\"selector_s\":%.9g,\"score_s\":%.9g,\"apply_s\":%.9g,\"pilot_s\":[%.9g,%.9g,%.9g]}",s.K,(long long)s.base,s.chosen,(long long)s.gain,names[s.selected],s.prep,s.sel,s.score,s.apply,s.pilot[0],s.pilot[1],s.pilot[2]);}
 printf("]}\n");fflush(stdout);
}
int main(int argc,char**argv){
 if(argc!=2)return 1;size_t W=stoull(argv[1]);if(!W||W>UINT32_MAX)return 2;
 vector<Byte> raw;array<char,65536>buf;size_t n;
 while((n=fread(buf.data(),1,buf.size(),stdin)))raw.insert(raw.end(),buf.data(),buf.data()+n);
 if(raw.size()<=W)return 3;
 vector<Stage> ref;N final=-1;
 // Minimal order counterbalance: forward then reversed, all paths on same two snapshots.
 for(int rep=0;rep<2;rep++)for(int k=0;k<4;k++){int m=rep?3-k:k;
  Run r=run(raw,W,m);if(final<0){ref=r.stages;final=r.finalcorrect;}
  if(final!=r.finalcorrect||ref.size()!=r.stages.size())return 4;
  for(size_t i=0;i<ref.size();i++)if(ref[i].all!=r.stages[i].all||ref[i].base!=r.stages[i].base||ref[i].chosen!=r.stages[i].chosen)return 5;
  print(r,m,rep);}
 return 0;
}