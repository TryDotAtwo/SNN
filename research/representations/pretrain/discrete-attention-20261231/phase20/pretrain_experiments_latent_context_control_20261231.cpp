// Additional strong statistical controls. Compile beside numeric.cpp.
#define main numeric_base_main
#include "numeric.cpp"
#undef main
#include <unordered_map>
#include <optional>
#include <numeric>
#include <sys/stat.h>
#include <set>
size_t filesize(string const&p){auto f=ifstream(p,ios::binary|ios::ate);return f.tellg();}
void initlogs(){for(int j=1;j<256;j++){L1[j]=-log2(j/256.0);L0[j]=-log2((256-j)/256.0);}}
tuple<Base,Model,vector<Record>> matched(const string&cp,const Data&d,size_t cap){
 auto [b,m,old]=loadcp(cp);size_t fixed=b.bytes()+m.depth();
 if(fixed>cap)throw runtime_error("cap smaller than fixed context code");
 size_t keep=(cap-fixed)/4;int r=m.bits(),K=1<<r;auto z=states(m,d.raw);
 vector<uint64_t> cnt(NC*size_t(K));vector<uint32_t> touch;
 for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){uint32_t key=(uint32_t(d.ctx[i][j])<<r)|z[i];if(!cnt[key])touch.push_back(key);cnt[key]+=d.y[i][j]?(1ULL<<32):1;}
 vector<pair<double,Record>> gains; b.nll=0;
 for(uint32_t key:touch){uint64_t p=cnt[key];Cnt c{uint32_t(p),uint32_t(p>>32)};int ix=key>>r,q=optimal(c);double bg=loss(c,b.q1[ix]),g=bg-loss(c,q);b.nll+=bg;if(g>0)gains.push_back({g,{uint16_t(ix),uint8_t(key&(K-1)),uint8_t(q)}});}
 sort(gains.begin(),gains.end(),[](auto a,auto b){if(a.first!=b.first)return a.first>b.first;return tie(a.second.c,a.second.z)<tie(b.second.c,b.second.z);});
 vector<Record> rows;double nll=b.nll;for(size_t i=0;i<min(keep,gains.size());i++){rows.push_back(gains[i].second);nll-=gains[i].first;}
 cout<<"MATCH "<<cp<<" cap="<<cap<<" bytes="<<fixed+4*rows.size()<<" nll="<<nll<<" rows="<<rows.size()<<"\n";
 return {b,m,rows};
}
struct TreeNode{uint8_t dep=0,x=0,best=0;uint32_t path=0;Cnt res{};vector<int> children;array<uint64_t,4> take{};};
struct TRow{uint16_t c;uint8_t k,q;uint32_t path;};
struct Tout{double nll=0;size_t rowbytes=0;vector<TRow>rows;};
using FVec=array<double,256>;
struct Forest{
 vector<TreeNode> nodes;unordered_map<uint64_t,int> links;const Base&b;size_t total_depth=0;
 Forest(const Data&d,const Base&b):nodes(NC),b(b){
  for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){
   int v=d.ctx[i][j];for(int dist=2;dist<=5&&dist<=int(i%DOC);dist++){
    uint8_t x=d.raw[i-dist];uint64_t key=(uint64_t(v)<<8)|x;auto it=links.find(key);
    if(it==links.end()){int ch=nodes.size(),dep=nodes[v].dep+1;
     uint32_t path=nodes[v].path|(uint32_t(x)<<(8*(dep-1)));TreeNode n;n.dep=dep;n.x=x;n.path=path;
     nodes.push_back(move(n));nodes[v].children.push_back(ch);links.emplace(key,ch);v=ch;
    }else v=it->second;
   }
   if(d.y[i][j])nodes[v].res.n1++;else nodes[v].res.n0++;
  }
  // links only needed when building. Actual active memory and CP both accounted separately.
  links.clear();links.rehash(0);
 }
 FVec dp(int v,double l){
  auto& a=nodes[v];FVec f{};for(int q=1;q<256;q++)f[q]=loss(a.res,q);
  for(int j:a.children){auto x=dp(j,l);for(int q=1;q<256;q++)f[q]+=x[q];}
  a.take.fill(0);
  if(a.dep){int k=min_element(f.begin()+1,f.end())-f.begin();a.best=k;
   // row bytes: uint16 c, uint8 depth, dep raw extra bytes, uint8 q.
   double repl=f[k]+l*(4+a.dep);
   for(int q=1;q<256;q++)if(repl<f[q]){f[q]=repl;a.take[q/64]|=1ULL<<(q%64);}
  }
  return f;
 }
 void emit(int v,int c,int q,Tout&out){
  auto&a=nodes[v];if(a.dep&&(a.take[q/64]>>(q%64)&1)){
   q=a.best;out.rowbytes+=4+a.dep;out.rows.push_back({uint16_t(c),a.dep,uint8_t(q),a.path});}
  out.nll+=loss(a.res,q);for(int j:a.children)emit(j,c,q,out);
 }
 Tout fit(double l){Tout out;for(int c=0;c<NC;c++)if(!nodes[c].children.empty()||nodes[c].res.n0||nodes[c].res.n1){auto f=dp(c,l);(void)f;emit(c,c,b.q1[c],out);}return out;}
};
void writetree(const string&cp,const vector<uint8_t>&base,const Tout&o){
 ofstream f(cp,ios::binary);f.write("SBT1",4);put(f,base.size(),4);for(auto x:base)put(f,x,1);put(f,o.rows.size(),4);
 for(auto r:o.rows){put(f,r.c,2);put(f,r.k,1);put(f,r.path,r.k);put(f,r.q,1);}
}
uint64_t tkey(int c,int k,uint32_t p){return uint64_t(c)<<40|uint64_t(k)<<32|p;}
void evaltree(const string&tree,const string&basecp,const Data&d){
 auto t=Clock::now();auto [b,m,old]=loadcp(basecp);auto baseline=readall(basecp);ifstream f(tree,ios::binary);char h[4];f.read(h,4);
 if(string(h,4)!="SBT1"||get(f,4)!=baseline.size())throw runtime_error("tree header");for(auto x:baseline)if(get(f,1)!=x)throw runtime_error("wrong embedded base");
 unordered_map<uint64_t,uint8_t> rows;auto n=get(f,4);for(uint32_t j=0;j<n;j++){int c=get(f,2),k=get(f,1);auto p=get(f,k);rows[tkey(c,k,p)]=get(f,1);}
 if(f.peek()!=EOF)throw runtime_error("tree length");double nll=0;uint64_t used=0;
 for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){
  int c=d.ctx[i][j],q=b.q1[c];uint32_t p=0;int k=0;for(int dist=2;dist<=5&&dist<=int(i%DOC);dist++){
   p|=uint32_t(d.raw[i-dist])<<(8*k);k++;auto it=rows.find(tkey(c,k,p));if(it!=rows.end())q=it->second;
  }nll+=d.y[i][j]?L1[q]:L0[q];
 }
 cout<<"TREEEVAL "<<tree<<" nll="<<nll<<" bpb="<<nll/d.raw.size()<<" sec="<<chrono::duration<double>(Clock::now()-t).count()<<"\n";
}
using Freq=vector<pair<uint8_t,uint32_t>>;
uint64_t ppmkey(int dep,uint64_t h){return uint64_t(dep)<<40|h;}
struct PPM{
 unordered_map<uint64_t,Freq> freqs;
 explicit PPM(const Data&d){for(size_t i=0;i<d.raw.size();i++){
  uint64_t p=0;for(int k=0;k<=5&&k<=int(i%DOC);k++){
   if(k)p|=uint64_t(d.raw[i-k])<<(8*(k-1));
   auto&v=freqs[ppmkey(k,p)];auto loc=find_if(v.begin(),v.end(),[&](auto q){return q.first==d.raw[i];});
   if(loc==v.end())v.push_back({d.raw[i],1});else loc->second++;
  }
 }}
 explicit PPM(const string&cp){ifstream f(cp,ios::binary);char h[4];f.read(h,4);if(string(h,4)!="PCF1")throw runtime_error("ppm magic");auto n=get(f,4);for(unsigned j=0;j<n;j++){
  int k=get(f,1);uint64_t p=0;for(int z=0;z<k;z++)p|=uint64_t(get(f,1))<<(8*z);
  auto&v=freqs[ppmkey(k,p)];auto a=get(f,2);for(unsigned z=0;z<a;z++){uint8_t x=get(f,1);uint32_t c=get(f,4);v.push_back({x,c});}
 }if(f.peek()!=EOF)throw runtime_error("ppm length");}
 void save(const string&cp){ofstream f(cp,ios::binary);f.write("PCF1",4);put(f,freqs.size(),4);vector<uint64_t> keys;
  for(auto&[k,v]:freqs)keys.push_back(k);sort(keys.begin(),keys.end());
  for(auto k:keys){int d=k>>40;put(f,d,1);put(f,k,d);auto&v=freqs[k];sort(v.begin(),v.end());put(f,v.size(),2);for(auto [x,c]:v){put(f,x,1);put(f,c,4);}}
 }
 double nll(const Data&d){double v=0;for(size_t i=0;i<d.raw.size();i++){
  int depth=min<int>(5,i%DOC);uint64_t p=0;for(int j=0;j<depth;j++)p|=uint64_t(d.raw[i-j-1])<<(8*j);
  array<bool,256> excluded{};int avail=256;bool found=false;
  for(int k=depth;k>=0;k--){uint64_t h=p&((1ULL<<(8*k))-1);auto it=freqs.find(ppmkey(k,h));if(it==freqs.end())continue;unsigned N=0,T=0,C=0;
   for(auto [x,c]:it->second)if(!excluded[x]){N+=c;T++;if(x==d.raw[i])C=c;}
   if(!T)continue;
   if(C){v+=log2(double(N+(T==avail?0:T))/C);found=true;break;}
   assert(T<avail);v+=log2(double(N+T)/T);
   for(auto [x,c]:it->second)if(!excluded[x]){excluded[x]=true;avail--;}
  }if(!found)v+=log2(double(avail));
 }return v;}
};
int main(int ac,char**av){
 cout.precision(17);cerr.precision(12);initlogs();if(ac<4)return 1;string cmd=av[1];Data d(readall(av[2]));
 if(cmd=="match"){auto st=Clock::now();size_t cap=stoull(av[4]);auto [b,m,rows]=matched(av[3],d,cap);writecp(av[5],b,m,{0,0,rows});cout<<"MATCH sec="<<chrono::duration<double>(Clock::now()-st).count()<<"\n";
 }else if(cmd=="treefit"){
  auto st=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-st).count();};
  auto [b,m,r]=loadcp(av[3]);vector<uint8_t> base=readall(av[3]);size_t cap=stoull(av[4]);string pre=av[5];double budget=stod(av[6]);Forest tree(d,b);
  cout<<"FOREST "<<tree.nodes.size()<<" construction sec="<<sec()<<"\n";double l=8;int calls=0;auto fit=[&](double l){calls++;auto x=tree.fit(l);cout<<"TREEFIT lambda="<<l<<" bytes="<<base.size()+12+x.rowbytes<<" nll="<<x.nll<<" sec="<<sec()<<"\n";return x;};
  auto size=[&](const Tout&x){return base.size()+12+x.rowbytes;};
  auto first=fit(l);writetree(pre+"-mdl.bin",base,first);
  optional<Tout> best;double lo=0,hi=8;
  if(size(first)<=cap){best=first;}else{lo=8;while(sec()<budget){hi*=2;auto s=fit(hi);if(size(s)<=cap){best=s;break;}lo=hi;}}
  if(best) while(sec()<budget&&size(*best)!=cap){double m=lo+(hi-lo)/2;if(m<=lo||m>=hi)break;auto s=fit(m);if(size(s)<=cap){hi=m;best=s;}else lo=m;}
  if(best) {writetree(pre+"-cap.bin",base,*best);cout<<"TREECAP bytes="<<size(*best)<<" nll="<<best->nll<<" calls="<<calls<<" sec="<<sec()<<" unresolved dual interval="<<lo<<","<<hi<<"\n";}
  else cout<<"TREECAP not run under cap\n";
 }else if(cmd=="treeeval"){for(int i=4;i<ac;i++)evaltree(av[i],av[3],d);
 }else if(cmd=="ppmfit"){auto st=Clock::now();PPM p(d);p.save(av[3]);cout<<"PPMFIT contexts="<<p.freqs.size()<<" bytes="<<filesize(av[3])<<" nll="<<p.nll(d)<<" sec="<<chrono::duration<double>(Clock::now()-st).count()<<"\n";
 }else if(cmd=="ppmeval"){auto st=Clock::now();PPM p(av[3]);double n=p.nll(d);cout<<"PPMEVAL nll="<<n<<" bpb="<<n/d.raw.size()<<" sec="<<chrono::duration<double>(Clock::now()-st).count()<<"\n";}
}
