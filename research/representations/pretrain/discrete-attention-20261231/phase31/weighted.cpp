// Weighted CGM1: explicit doc positions/capped suffix horizon; integer posterior count tickets.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
using namespace std; using Clock=chrono::steady_clock;
using Rows=vector<pair<uint8_t,uint8_t>>;constexpr int DOC=256;double L0[256],L1[256];uint64_t WSCALE=1;
void ck(bool z,const char*s){if(!z)throw runtime_error(s);}
vector<uint8_t> readall(string p){ifstream f(p,ios::binary);ck(bool(f),"file");return vector<uint8_t>(istreambuf_iterator<char>(f),{});}
void writeall(string s,const vector<uint8_t>&v){ofstream f(s,ios::binary);f.write((const char*)v.data(),v.size());ck(bool(f),"write");}
void put(vector<uint8_t>&v,uint64_t z,int n){for(int i=0;i<n;i++){v.push_back(z&255);z>>=8;}}
uint32_t get(const vector<uint8_t>&v,size_t&p,int n){ck(p+n<=v.size(),"truncated");uint32_t z=0;for(int i=0;i<n;i++)z|=uint32_t(v[p++])<<(8*i);return z;}
void var(vector<uint8_t>&v,unsigned z){while(z>=128){v.push_back((z&127)|128);z>>=7;}v.push_back(z);}
unsigned varget(const vector<uint8_t>&v,size_t&p){unsigned x=get(v,p,1);return x<128?x:((x&127)|(get(v,p,1)<<7));}
int gsize(int len,int n){if(!n)return 0;int tag=2*len+(n==1);return len+(tag<128?1:2)+(n==1?0:1)+2*n;}
struct Model{array<uint8_t,255> root{};map<string,Rows> group;};
void rowcheck(const Rows&r){int last=-1;for(auto [p,q]:r){ck(p>last&&p<255&&q,"row");last=p;}}
vector<uint8_t> pack(const Model&m){
 vector<uint8_t> v={'C','G','M','1'};for(auto q:m.root){ck(q,"root");v.push_back(q);}put(v,m.group.size(),4);
 for(auto &[k,r]:m.group){ck(k.size()<DOC&&!r.empty()&&r.size()<=255,"group");rowcheck(r);var(v,2*k.size()+(r.size()==1));v.insert(v.end(),k.begin(),k.end());if(r.size()!=1)v.push_back(r.size());for(auto[p,q]:r){v.push_back(p);v.push_back(q);}}
 return v;
}
Model oldmodel(const vector<uint8_t>&v){
 bool tree=v.size()>4&&string(v.begin(),v.begin()+4)=="SBT1";size_t p=tree?4:0;uint32_t nbase=tree?get(v,p,4):v.size();ck(p+nbase<=v.size()&&nbase>=269,"base length");size_t b=p,bend=p+nbase;
 ck(string(v.begin()+p,v.begin()+p+4)=="SBN1","base magic");p+=4;ck(get(v,p,1)==0&&get(v,p,1)==0,"base mode");Model m;
 for(auto&q:m.root){q=get(v,p,1);ck(q,"base q");}auto n=get(v,p,4);
 map<string,map<int,int>> g;
 for(unsigned i=0;i<n;i++){int c=get(v,p,2),q=get(v,p,1);int prev=c/255,z=c%255;ck(prev<=256&&q,"base record");string k=prev==256?string():string(1,char(prev));g[k][z]=q;}
 ck(get(v,p,4)==0&&p==bend,"base tail");
 if(tree){n=get(v,p,4);for(unsigned i=0;i<n;i++){int c=get(v,p,2),k=get(v,p,1);ck(c/255<256&&k>0&&k<DOC-1,"tree row");string key(1,char(c/255));for(int j=0;j<k;j++)key.push_back(char(get(v,p,1)));int q=get(v,p,1);ck(q,"tree q");g[key][c%255]=q;}}
 ck(p==v.size(),"old tail");for(auto &[k,rs]:g){Rows r;for(auto[p,q]:rs)r.emplace_back(p,q);m.group[k]=move(r);}return m;
}
Model unpack(const vector<uint8_t>&v){
 if(v.size()<4||string(v.begin(),v.begin()+4)!="CGM1")return oldmodel(v);
 Model m;size_t p=4;for(auto&q:m.root)q=get(v,p,1);auto n=get(v,p,4);
 for(unsigned i=0;i<n;i++){
  auto t=varget(v,p);int len=t/2;ck(len<DOC&&p+len<=v.size(),"context len");string k(v.begin()+p,v.begin()+p+len);p+=len;
  int r=t%2?1:get(v,p,1);ck(r&&r<=255,"group rows");Rows x;for(int j=0;j<r;j++){auto a=get(v,p,1),q=get(v,p,1);x.emplace_back(a,q);}rowcheck(x);ck(m.group.emplace(k,move(x)).second,"duplicate");
 }ck(p==v.size()&&pack(m)==v,"noncanonical");return m;
}
struct Trie{map<uint8_t,int> ch;Rows rows;};
struct Ledger{array<uint64_t,256> count{};double bits=0;int nodes=0;};
Ledger score(const Model&m,const vector<uint8_t>&raw,const vector<uint8_t>&pos){
 vector<Trie> tr(1);for(auto &[k,rs]:m.group)if(!k.empty()){int v=0;for(uint8_t x:k){auto it=tr[v].ch.find(x);if(it==tr[v].ch.end()){int j=tr.size();tr[v].ch[x]=j;tr.emplace_back();v=j;}else v=it->second;}tr[v].rows=rs;}
 Ledger l;l.nodes=tr.size();for(size_t i=0;i<raw.size();i++){
  auto q=m.root;int p=pos[i];
  if(!p){auto it=m.group.find("");if(it!=m.group.end())for(auto[x,y]:it->second)q[x]=y;}
  else{int v=0;for(int k=1;k<=p;k++){auto it=tr[v].ch.find(raw[i-k]);if(it==tr[v].ch.end())break;v=it->second;for(auto[x,y]:tr[v].rows)q[x]=y;}}
  int h=1;for(int j=7;j>=0;j--){int y=(raw[i]>>j)&1,z=q[h-1];ck(z,"probability");l.count[y?z:256-z]++;h=2*h+y;}
 }
 for(int j=1;j<256;j++)l.bits+=l.count[j]*(8-log2(double(j)));return l;
}
struct Count{int p;uint64_t a,b;};struct Gain{uint8_t p,q;double g;};
double loss(uint64_t a,uint64_t b,int q){return (double(a)*L0[q]+double(b)*L1[q])/double(WSCALE);}
int opt(uint64_t a,uint64_t b){ck(a||b,"empty");int q=clamp<int>((unsigned __int128)b*256/((unsigned __int128)a+b),1,255),r=clamp(q+1,1,255);return loss(a,b,q)<=loss(a,b,r)?q:r;}
struct Node{
 string key; bool bos=false;
 vector<int> child;vector<pair<uint8_t,uint64_t>> direct;Rows active;
 vector<Count> exposed;vector<Gain> gains;
 vector<double> prefix;double offset=0;int oldsize=0;double root_gain=0;Rows root_edit;
};
struct Choice{double raw=0;int delta=0;uint8_t how=0;uint16_t k=0;};
bool better(const Choice&a,const Choice&b,double lam){double x=a.raw-lam*a.delta,y=b.raw-lam*b.delta;return x>y||(x==y&&(a.delta<b.delta||(a.delta==b.delta&&a.raw>b.raw)));}
struct Entry{string k;int t;uint64_t w;};
struct Search{
 const vector<uint8_t>&raw;const Model&m;vector<Node> node;vector<Entry> entries;vector<Choice> dp;uint64_t count_cells=0,merge_cells=0,proposal_rows=0;int maxdepth=0;
 Search(const vector<uint8_t>&x,const Model&z,const vector<uint8_t>&pos,const vector<uint64_t>&weights):raw(x),m(z){
  node.emplace_back();int bos=make("",0,true);
  for(size_t i=0;i<raw.size();i++){int p=pos[i];if(!p){node[bos].direct.emplace_back(raw[i],weights[i]);continue;}string k;k.resize(p);for(int j=0;j<p;j++)k[j]=char(raw[i-j-1]);entries.push_back({move(k),raw[i],weights[i]});}
  for(auto&[k,r]:m.group)if(!k.empty())entries.push_back({k,-1,0});
  sort(entries.begin(),entries.end(),[](const Entry&a,const Entry&b){return a.k<b.k||(a.k==b.k&&a.t<b.t);});
  int i=0;while(i<(int)entries.size()){int j=i+1;while(j<(int)entries.size()&&entries[j].k[0]==entries[i].k[0])j++;build(i,j,1,0);i=j;}
  vector<Entry>().swap(entries);
  int used=0;for(int i=1;i<(int)node.size();i++)used+=!node[i].active.empty();ck(used==(int)m.group.size(),"lost active context");
  for(int i=(int)node.size()-1;i>=0;i--)aggregate(i);auto q=m.root;local(0,q);dp.resize(node.size());
 }
 int make(string k,int parent,bool bos=false){
  int j=node.size();node.emplace_back();node[j].key=move(k);node[j].bos=bos;node[parent].child.push_back(j);auto it=m.group.find(node[j].key);
  if(it!=m.group.end()){node[j].active=it->second;node[j].oldsize=gsize(node[j].key.size(),node[j].active.size());}maxdepth=max(maxdepth,(int)node[j].key.size());return j;
 }
 void build(int lo,int hi,int d,int parent){
  const auto&a=entries[lo].k;const auto&b=entries[hi-1].k;int l=d;while(l<(int)min(a.size(),b.size())&&a[l]==b[l])l++;
  int v=make(a.substr(0,d),parent);bool marker=false;int i=lo;while(i<hi&&(int)entries[i].k.size()==l){if(entries[i].t<0)marker=true;i++;}
  if(marker&&l>d)v=make(a.substr(0,l),v);
  for(int j=lo;j<i;j++)if(entries[j].t>=0)node[v].direct.emplace_back(entries[j].t,entries[j].w);
  while(i<hi){ck((int)entries[i].k.size()>l,"bad suffix sort");int j=i+1;while(j<hi&&entries[j].k[l]==entries[i].k[l])j++;build(i,j,l+1,v);i=j;}
 }
 void aggregate(int v){
  auto&n=node[v];array<uint64_t,255>a{},b{};
  for(auto [x,w]:n.direct){int h=1;for(int j=7;j>=0;j--){int y=(x>>j)&1;if(y)b[h-1]+=w;else a[h-1]+=w;h=2*h+y;}}
  for(int c:n.child){auto&ch=node[c];size_t j=0;for(auto t:ch.exposed){while(j<ch.active.size()&&ch.active[j].first<t.p)j++;merge_cells++;if(j<ch.active.size()&&ch.active[j].first==t.p)continue;a[t.p]+=t.a;b[t.p]+=t.b;}}
  for(int p=0;p<255;p++)if(a[p]||b[p])n.exposed.push_back({p,a[p],b[p]});count_cells+=n.exposed.size();
 }
 void local(int v,array<uint8_t,255>&q){
  auto&n=node[v];array<uint8_t,255> old=q;for(auto[p,k]:n.active)old[p]=k;
  if(!v){for(auto[p,a,b]:n.exposed){int k=opt(a,b);double g=loss(a,b,q[p])-loss(a,b,k);if(g>0){n.root_gain+=g;n.root_edit.emplace_back(p,k);}}}
  else{
   for(auto[p,a,b]:n.exposed){int k=opt(a,b);double f=loss(a,b,q[p]),g=f-loss(a,b,k);n.offset+=loss(a,b,old[p])-f;if(g>0)n.gains.push_back({(uint8_t)p,(uint8_t)k,g});}
   sort(n.gains.begin(),n.gains.end(),[](const Gain&a,const Gain&b){return a.g>b.g||(a.g==b.g&&a.p<b.p);});n.prefix.push_back(0.);for(auto g:n.gains)n.prefix.push_back(n.prefix.back()+g.g);proposal_rows+=n.gains.size();
  }
  auto x=q;q=old;for(int c:n.child)local(c,q);q=x;
 }
 Choice solve(double lam){
  for(int v=(int)node.size()-1;v>=0;v--){
   auto&n=node[v];Choice best,child;child.how=2;for(int c:n.child){child.raw+=dp[c].raw;child.delta+=dp[c].delta;}if(better(child,best,lam))best=child;
   if(!v){Choice e{n.root_gain,0,1,0};if(better(e,best,lam))best=e;}
   else for(int k=0;k<(int)n.prefix.size();k++){Choice e{n.offset+n.prefix[k],gsize(n.key.size(),k)-n.oldsize,1,(uint16_t)k};if(better(e,best,lam))best=e;}
   dp[v]=best;
  }return dp[0];
 }
 void apply(int v,Model&out,int&edits,int&born,int&gone,int&rowadds,int&rowdrops){
  auto n=dp[v];auto &a=node[v];if(n.how==2){for(int c:a.child)apply(c,out,edits,born,gone,rowadds,rowdrops);return;}if(n.how!=1)return;
  if(!v){if(a.root_edit.empty())return;edits++;for(auto[p,q]:a.root_edit)out.root[p]=q;return;}
  Rows r;for(int j=0;j<n.k;j++)r.emplace_back(a.gains[j].p,a.gains[j].q);sort(r.begin(),r.end());if(r==a.active)return;
  edits++;if(a.active.empty()&&!r.empty())born++;if(!a.active.empty()&&r.empty())gone++;
  for(auto[p,q]:r)if(none_of(a.active.begin(),a.active.end(),[&](auto x){return x.first==p;}))rowadds++;
  for(auto[p,q]:a.active)if(none_of(r.begin(),r.end(),[&](auto x){return x.first==p;}))rowdrops++;
  if(r.empty())out.group.erase(a.key);else out.group[a.key]=move(r);
 }
};
int main(int ac,char**av){
 cout.precision(17);for(int q=1;q<256;q++){L0[q]=-log2((256-q)/256.);L1[q]=-log2(q/256.);}string cmd=av[1];
 if(cmd=="convert"){auto b=readall(av[2]);auto m=oldmodel(b);auto cp=pack(m);writeall(av[3],cp);cout<<"{\"kind\":\"convert\",\"old_wire\":"<<b.size()<<",\"new_wire\":"<<cp.size()<<",\"groups\":"<<m.group.size()<<"}\n";return 0;}
 auto raw=readall(av[2]);auto cp=readall(av[3]);auto m=unpack(cp);auto pos=readall(av[cmd=="score"?4:7]);ck(pos.size()==raw.size()&&!pos.empty()&&pos[0]==0,"doc positions");for(size_t i=1;i<pos.size();i++)ck(!pos[i]||pos[i]==min(255,(int)pos[i-1]+1),"doc position recurrence");auto start=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-start).count();};
 if(cmd=="score"){auto l=score(m,raw,pos);cout<<"{\"kind\":\"SCORE\",\"wire\":"<<cp.size()<<",\"bits\":"<<l.bits<<",\"bpb\":"<<l.bits/raw.size()<<",\"sec\":"<<sec()<<",\"lookup_nodes\":"<<l.nodes<<",\"counts\":[";for(int j=0;j<256;j++)cout<<(j?",":"")<<l.count[j];cout<<"]}\n";return 0;}
 ck(cmd=="sweep","command");int cap=stoi(av[5]);double budget=stod(av[6]);auto wt=readall(av[8]);WSCALE=stoull(av[9]);ck(WSCALE&&wt.size()==8*raw.size()&&(unsigned __int128)WSCALE*raw.size()<=(1ULL<<62),"weight scale");vector<uint64_t>weights(raw.size());for(size_t i=0;i<weights.size();i++){uint64_t w=0;for(int j=0;j<8;j++)w|=uint64_t(wt[8*i+j])<<(8*j);ck(w<=WSCALE,"weight ticket");weights[i]=w;}Search s(raw,m,pos,weights);double prep=sec();int calls=0,allowed=cap-(int)cp.size();
 auto solve=[&](double l){calls++;return s.solve(l);};double lo=8,hi=8;auto a=solve(lo),b=a;
 bool feasible=a.delta<=allowed;if(!feasible){
  hi=64.*raw.size()+1.;b=solve(hi);feasible=b.delta<=allowed;
  while(feasible&&sec()<budget){
   double mid=(a.raw-b.raw)/(a.delta-b.delta);if(!(mid>lo&&mid<hi))break;
   auto v=solve(mid);if(v.delta<=allowed){if(v.delta==b.delta&&v.raw==b.raw){hi=mid;break;}b=v;hi=mid;}
   else{if(v.delta==a.delta&&v.raw==a.raw){lo=mid;break;}a=v;lo=mid;}
  }
 }
 if(!feasible){cout<<"{\"kind\":\"SWEEP\",\"status\":\"no feasible antichain\",\"sec\":"<<sec()<<"}\n";return 2;}
 auto best=solve(hi);Model out=m;int edits=0,born=0,gone=0,adds=0,drops=0;s.apply(0,out,edits,born,gone,adds,drops);
 auto ans=pack(out);ck((int)ans.size()==(int)cp.size()+best.delta&&ans.size()<=(size_t)cap,"wire accounting");
 writeall(av[4],ans);int depth=0;uint64_t rows=0;for(auto &[k,r]:out.group){depth=max(depth,(int)k.size());rows+=r.size();}
 cout<<"{\"kind\":\"SWEEP\",\"wire\":"<<ans.size()<<",\"predicted_gain_bits\":"<<best.raw<<",\"delta_bytes\":"<<best.delta<<",\"price\":"<<hi<<",\"dp_calls\":"<<calls<<",\"prep_sec\":"<<prep<<",\"sec\":"<<sec()<<",\"candidate_context_nodes\":"<<s.node.size()<<",\"count_cells\":"<<s.count_cells<<",\"merge_cells\":"<<s.merge_cells<<",\"proposal_rows\":"<<s.proposal_rows<<",\"max_candidate_depth\":"<<s.maxdepth<<",\"edits\":"<<edits<<",\"group_births\":"<<born<<",\"group_deaths\":"<<gone<<",\"row_adds\":"<<adds<<",\"row_drops\":"<<drops<<",\"groups\":"<<out.group.size()<<",\"rows\":"<<rows<<",\"max_active_depth\":"<<depth<<"}\n";
}

