#include <bits/stdc++.h>
using namespace std;
using Clock=chrono::steady_clock;
double seconds(Clock::time_point a){return chrono::duration<double>(Clock::now()-a).count();}
template<class T> T readn(istream &s){T x;s.read((char*)&x,sizeof x);if(!s)throw runtime_error("read");return x;}
string load(string p){ifstream f(p,ios::binary);if(!f)throw runtime_error(p);return string(istreambuf_iterator<char>(f),{});}
void u16(ostream&o,unsigned x){o.put(x);o.put(x>>8);}
void u32(ostream&o,unsigned x){for(int i=0;i<4;i++)o.put(x>>(8*i));}
void varint(ostream&o,uint64_t x){for(;x>=128;x>>=7)o.put((x&127)|128);o.put(x);}
int varsize(size_t x){int n=1;while(x>=128)x>>=7,n++;return n;}
// positive projective dyadics. Directed mode -1,+1, approximate 0.
// All arithmetic on significands in the normal range, no FTZ dependency.
struct S{double m=0;int64_t e=0;};
S norm(double m,int64_t e=0){if(m==0)return {}; if(!isfinite(m)||m<0)throw runtime_error("scaled positive");int n;double v=frexp(m,&n);return {v,e+n};}
S num(double x){return norm(x);}
double rnd(double x,int dir){return dir==0?x:nextafter(x,dir>0?INFINITY:0.0);}
S add(S a,S b,int dir=0){if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)swap(a,b);int64_t d=a.e-b.e;
 if(d>60){return dir>0?norm(nextafter(a.m,INFINITY),a.e):a;}
 return norm(rnd(a.m+ldexp(b.m,-int(d)),dir),a.e);}
S mul(S a,S b,int dir=0){if(!a.m||!b.m)return {};return norm(rnd(a.m*b.m,dir),a.e+b.e);}
S divi(S a,S b,int dir=0){if(!b.m)throw runtime_error("zero denominator");if(!a.m)return {};return norm(rnd(a.m/b.m,dir),a.e-b.e);}
int cmp(S a,S b){if(!a.m)return b.m?-1:0;if(!b.m)return 1;if(a.e!=b.e)return a.e<b.e?-1:1;return (a.m>b.m)-(a.m<b.m);}
double log2s(S a){return a.m?double(a.e)+log2(a.m):-INFINITY;}
double asd(S a){return !a.m||a.e< -1074?0:a.e>1023?INFINITY:ldexp(a.m,int(a.e));}
struct I{S lo,hi;};
struct Edge{uint32_t end,id;I inv;S mid;};
struct Node{array<int,256> next;int token=-1;Node(){next.fill(-1);}};
struct Data{string text;vector<string> tok;vector<uint32_t> initial;vector<uint8_t> bd;vector<S> plo,phi,pmid;vector<uint64_t> row;vector<Edge> edges;int T;
 Data(string raw,string ev,string lib):text(load(raw)){
  T=text.size();ifstream f(ev,ios::binary);if(readn<uint64_t>(f)!=uint64_t(T))throw runtime_error("event T");
  bd.resize(T);plo.resize(T);phi.resize(T);pmid.resize(T);
  for(int t=0;t<T;t++){readn<uint32_t>(f);bd[t]=readn<uint8_t>(f);double l=readn<double>(f),h=readn<double>(f);
   if(bd[t]>1||!(l>0&&l<=h&&h<=1))throw runtime_error("prob enclosures");
   plo[t]=num(l);phi[t]=num(h);pmid[t]=num(l+(h-l)/2);}
  if(f.peek()!=EOF)throw runtime_error("event extra bytes");
  ifstream s(lib,ios::binary);unsigned M=readn<uint32_t>(s);tok.resize(M);initial.resize(M);vector<Node> trie(1);
  for(unsigned j=0;j<M;j++){unsigned n=readn<uint32_t>(s);initial[j]=readn<uint32_t>(s);tok[j].resize(n);s.read(tok[j].data(),n);if(!s||!n)throw runtime_error("token");
   int q=0;for(unsigned char c:tok[j]){int p=trie[q].next[c];if(p<0){p=trie.size();trie[q].next[c]=p;trie.emplace_back();}q=p;}
   if(trie[q].token>=0)throw runtime_error("duplicate");trie[q].token=j;}
  row.resize(T+1);uint64_t censored=0;
  for(int t=0;t<T;t++){
   row[t]=edges.size();if(!bd[t])continue;
   int q=0;I inv={num(1),num(1)};S m=num(1);
   for(int e=t;e<T;e++){
    q=trie[q].next[uint8_t(text[e])];if(q<0)break;
    inv.lo=divi(inv.lo,phi[e],-1);inv.hi=divi(inv.hi,plo[e],1);m=divi(m,pmid[e]);
    if(trie[q].token>=0){if(e+1<T&&!bd[e+1])throw runtime_error("invalid boundary");
     edges.push_back({uint32_t(e+1),uint32_t(trie[q].token),inv,m});}
    if(e+1==T){vector<int> todo;for(int z:trie[q].next)if(z>=0)todo.push_back(z);
     while(!todo.empty()){int z=todo.back();todo.pop_back();if(trie[z].token>=0){edges.push_back({uint32_t(T),uint32_t(trie[z].token),inv,m});censored++;}
      for(int k:trie[z].next)if(k>=0)todo.push_back(k);}}
   }
  }row[T]=edges.size();
  cerr<<"compiled edges "<<edges.size()<<" censored "<<censored<<" arena bytes "<<edges.capacity()*sizeof(Edge)+row.capacity()*sizeof(uint64_t)+3*plo.capacity()*sizeof(S)+bd.capacity()<<endl;
 }
};
struct Model{int g=0,b=16;vector<unsigned> k;};
bool same(const Model&a,const Model&b){return a.g==b.g&&a.b==b.b&&a.k==b.k;}
unsigned D(const Model&m){return 1u<<m.b;}
unsigned active(const Model&m){return count_if(m.k.begin(),m.k.end(),[](auto k){return k>0;});}
int cost(const Data&d,const Model&m){if(!m.g)return 0;int z=12;unsigned M=active(m);for(unsigned j=0;j<m.k.size();j++)if(m.k[j])z+=varsize(d.tok[j].size())+d.tok[j].size()+(M>1?(m.b+7)/8:0);return z;}
void validate(const Data&d,const Model&m){if(m.k.size()!=d.tok.size()||m.g<0||m.g>255||m.b<1||m.b>16)throw runtime_error("model");if(!m.g)return;if(accumulate(m.k.begin(),m.k.end(),uint64_t(0))!=D(m)||!active(m))throw runtime_error("tickets");}
vector<S> weights(const Model&m){vector<S>w;for(unsigned k:m.k)w.push_back(num(ldexp(double(m.g)*k,-8-m.b)));return w;}
S solve(const Data&d,const Model&m,int dir,vector<S>*out=nullptr){validate(d,m);if(!m.g&&!out)return num(1);
 auto w=weights(m);S f=num(1.0-m.g/256.0);
 vector<S>a(d.T+1);a[0]=num(1);
 for(int t=0;t<d.T;t++){
  S at=a[t];a[t+1]=add(a[t+1],d.bd[t]?mul(at,f,dir):at,dir);
  for(uint64_t i=d.row[t];i<d.row[t+1];i++){auto &v=d.edges[i];if(!w[v.id].m)continue;
   S r=dir<0?v.inv.lo:dir>0?v.inv.hi:v.mid;
   a[v.end]=add(a[v.end],mul(mul(at,w[v.id],dir),r,dir),dir);}
 }S ans=a.back();if(out)*out=move(a);return ans;}
I enclosure(const Data&d,const Model&m){return {solve(d,m,-1),solve(d,m,1)};}
I paid(I v,int bytes){if(v.lo.m)v.lo.e-=8ll*bytes;if(v.hi.m)v.hi.e-=8ll*bytes;return v;}
struct Stats{vector<double> c,invlog,cover;double base=0,native=0;};
// Expected complete-data sufficient counts from FP64 (proposal only).
Stats posterior(const Data&d,const Model&m){
 vector<S>a;S Z=solve(d,m,0,&a);auto w=weights(m);S f=num(1.0-m.g/256.0);
 vector<S>b(d.T+1);b[d.T]=num(1);Stats st;st.c.resize(m.k.size());st.invlog.resize(m.k.size());st.cover.resize(m.k.size());vector<unsigned> bd(d.T+1);for(int i=0;i<d.T;i++)bd[i+1]=bd[i]+d.bd[i];
 for(int t=d.T-1;t>=0;t--){
  S bb=d.bd[t]?mul(f,b[t+1]):b[t+1];S qa=divi(a[t],Z);
  if(d.bd[t])st.base+=asd(mul(qa,bb));
  for(uint64_t i=d.row[t];i<d.row[t+1];i++){auto &v=d.edges[i];if(!w[v.id].m)continue;
   S term=mul(mul(w[v.id],v.mid),b[v.end]);bb=add(bb,term);
   double r=asd(mul(qa,term));if(!isfinite(r))throw runtime_error("posterior");
   st.c[v.id]+=r;st.native+=r;st.cover[v.id]+=r*(bd[v.end]-bd[t]);st.invlog[v.id]+=r*log2s(v.mid);}
  b[t]=bb;
 }
 // Independent numeric consistency diagnostic; not used as exact acceptance.
 if(!isfinite(log2s(b[0])))throw runtime_error("FB nonpositive");
 return st;
}
vector<unsigned> allocate(const vector<double>&c,const vector<uint8_t>&on,unsigned D){
 struct Entry{double gain;unsigned j;bool operator<(const Entry&o)const{return gain<o.gain||(gain==o.gain&&j>o.j);}};
 vector<unsigned> k(c.size());priority_queue<Entry>q;
 unsigned M=0;for(unsigned j=0;j<c.size();j++)if(on[j]){k[j]=1;M++;q.push({c[j]*log(2.0),j});}
 if(!M||M>D)throw runtime_error("allocate support");
 for(unsigned l=M;l<D;l++){unsigned j=q.top().j;q.pop();k[j]++;q.push({c[j]*log1p(1.0/k[j]),j});}
 return k;
}
int gate(double n,double b){if(!(n>0))return 0;double z=256*n/(n+b);int a=max(1,min(255,int(floor(z)))),c=max(1,min(255,int(ceil(z))));
 auto f=[&](int x){return n*log(x/256.)+b*log1p(-x/256.);};return f(c)>f(a)?c:a;
}
Model mstep(const Model&old,const Stats&s){Model m=old;vector<uint8_t>on(m.k.size());for(unsigned j=0;j<m.k.size();j++)on[j]=m.k[j]>0;
 m.g=gate(s.native,s.base);m.k=allocate(s.c,on,D(m));return m;}
// Code-aware support proposal via deterministic transformed-path surrogate.
// Holding old gate fixed, drop all edges of rejected tokens, replacing them
// with ordinary paths. Optimize the expected log WEIGHT of transformed old
// latent paths minus ACTUAL additive wire on the one-byte grid. Entropy
// collisions are not counted, so this is NOT an EM bound. Verify true marginal.
Model reduced(const Data&d,const Model&m,const Stats&s,int bits){
 const int Dn=1<<bits,M=s.c.size();double lg=log2(m.g/256.),lf=log2(1-m.g/256.);
 vector<double>a(Dn+1,-INFINITY),b(Dn+1,-INFINITY);a[0]=0;
 vector<uint16_t>back(size_t(M)*(Dn+1)),chosen(Dn+1);
 vector<double>lk(Dn+1);for(int k=1;k<=Dn;k++)lk[k]=log2(double(k)/Dn);
 for(int j=0;j<M;j++){
  b=a;fill(chosen.begin(),chosen.end(),0);
  if(m.k[j]&&s.c[j]>0){
   double v=s.c[j]*lg+s.invlog[j]-s.cover[j]*lf-8*(varsize(d.tok[j].size())+d.tok[j].size()+(bits+7)/8);
   for(int k=1;k<=Dn;k++){
    double z=v+s.c[j]*lk[k];
    for(int n=k;n<=Dn;n++){double x=a[n-k]+z;if(x>b[n]){b[n]=x;chosen[n]=k;}}
   }
  }
  copy(chosen.begin(),chosen.end(),back.begin()+size_t(j)*(Dn+1));a.swap(b);
 }
 Model r;r.b=bits;r.k.resize(M);int remaining=Dn;double n=0,bcount=s.base;
 for(int j=M-1;j>=0;j--){int k=back[size_t(j)*(Dn+1)+remaining];r.k[j]=k;remaining-=k;
  if(k)n+=s.c[j];else bcount+=s.cover[j];}
 if(remaining||!n)throw runtime_error("support proposal");
 r.g=gate(n,bcount);
 // Exact singleton representation omits ticket bytes; this does not invalidate
 // proposal validity, only changes price left for true candidate comparison.
 return r;
}
void write_model(const Data&d,const Model&m,string inner,string out){
 ofstream f(out,ios::binary);if(!m.g){f.write(inner.data(),inner.size());return;}
 f.write("TAP1",4);u32(f,inner.size());f.write(inner.data(),inner.size());f.put(m.g);f.put(m.b);u16(f,active(m));
 for(unsigned j=0;j<m.k.size();j++)if(m.k[j]){varint(f,d.tok[j].size());f.write(d.tok[j].data(),d.tok[j].size());if(active(m)>1)for(int b=0;b<(m.b+7)/8;b++)f.put(m.k[j]>>(8*b));}
 if(int(f.tellp())!=int(inner.size())+cost(d,m))throw runtime_error("wire cost");
}
void pairjson(ostream&o,I x){o<<"{\"lo_m\":"<<setprecision(17)<<x.lo.m<<",\"lo_e\":"<<x.lo.e<<",\"hi_m\":"<<x.hi.m<<",\"hi_e\":"<<x.hi.e<<"}";}
int main(int argc,char**argv){
 if(argc!=9){cerr<<"raw events proposal.bin inner.bin result.json output.bin seconds cap\n";return 1;}
 auto start=Clock::now();Data d(argv[1],argv[2],argv[3]);double compile=seconds(start);string inner=load(argv[4]);
 double budget=stod(argv[7]);int cap=stoi(argv[8])-inner.size(); if(cap<0)throw runtime_error("cap");int M=d.tok.size();
 Model base;base.k.resize(M);I unit={num(1),num(1)},bestI=unit;Model best=base;double cp=0,n=0,b=count(d.bd.begin(),d.bd.end(),1);
 vector<double>c(M);vector<uint8_t>all(M,1);for(int j=0;j<M;j++){c[j]=d.initial[j];n+=c[j];int len=0;for(unsigned char z:d.tok[j])if((z&192)!=128)len++;cp+=len*c[j];}
 Model initial;initial.b=16;initial.g=gate(n,max(0.0,b-cp));initial.k=allocate(c,all,D(initial));
 struct Record{string phase;int gate,bits,active,bytes;I Ival;double wall;string status;};
 vector<Record>log;uint64_t probes=0,ems=0;double worst_step=0;bool unresolved=false;string stop;
 auto probe=[&](const Model&m,const string&phase,I &v)->bool{
  if(cost(d,m)>cap){return false;}auto t=Clock::now();v=enclosure(d,m);worst_step=max(worst_step,seconds(t));probes++;
  I p=paid(v,cost(d,m)),old=paid(bestI,cost(d,best));string state;
  if(cmp(p.lo,old.hi)>0){best=m;bestI=v;state="strict_paid_accept";write_model(d,best,inner,argv[6]);}
  else if(cmp(p.hi,old.lo)<=0){state="no_paid_gain";}
  else{state="paid_unresolved";unresolved=true;}
  log.push_back({phase,m.g,m.b,int(active(m)),cost(d,m),v,seconds(start),state});
  cerr<<phase<<" gate "<<m.g<<" support "<<active(m)<<" bytes "<<cost(d,m)<<" raw bits "<<setprecision(12)<<log2s(v.lo)<<".."<<log2s(v.hi)<<" paid "<<log2s(p.lo)<<" "<<state<<" @ "<<seconds(start)<<endl;
  return true;
 };
 // This time gate reserves last measured full proposal/replay cost, not
 // correctness or a statistical stopping tolerance.
 auto can=[&](){return seconds(start)+worst_step<budget;};
 I aI;probe(initial,"initial16",aI);Model current=initial;Stats last;bool reduced_tried=false;unsigned it=0;
 // At least one alternate wire class is evaluated after a full posterior
 // and before consuming remaining budget on the best positive branch.
 while(can()){
  auto t=Clock::now();last=posterior(d,current);ems++;
  Model next=mstep(current,last);
  if(!reduced_tried){reduced_tried=true;Model small=reduced(d,current,last,8);I v;
   if(can()&&probe(small,"support8",v)){
    // Continue the most promising *priced* branch, including below-zero
    // initialization, but preserve base as deployment incumbent.
    if(cmp(paid(v,cost(d,small)).lo,paid(aI,cost(d,current)).hi)>0){current=small;aI=v;worst_step=max(worst_step,seconds(t));continue;}
   }
  }
  if(same(next,current)){stop="finite_EM_fixed_point";break;}
  I ni;if(!can()||!probe(next,"EM"+to_string(++it),ni)){stop="budget_or_cap";break;}
  if(cmp(ni.lo,aI.hi)>0){current=next;aI=ni;}
  else{stop=cmp(ni.hi,aI.lo)<=0?"no_strict_EM_gain":"EM_unresolved";if(stop=="EM_unresolved")unresolved=true;break;}
  worst_step=max(worst_step,seconds(t));
 }
 if(stop.empty())stop="budget";
 // Emit only certified paid improvement. All score interval endpoints
 // are dyadic exact; logs below are display only.
 write_model(d,best,inner,argv[6]);
 ofstream o(argv[5]);o<<"{\"T\":"<<d.T<<",\"library\":"<<M<<",\"edges\":"<<d.edges.size()<<",\"edge_bytes_reserved\":"<<d.edges.capacity()*sizeof(Edge)<<",\"compile_seconds\":"<<compile<<",\"wall_seconds\":"<<seconds(start)<<",\"probes\":"<<probes<<",\"posterior_passes\":"<<ems<<",\"stop\":\""<<stop<<"\",\"unresolved\":"<<(unresolved?"true":"false")<<",\"gate\":"<<best.g<<",\"ticket_bits\":"<<best.b<<",\"active\":"<<active(best)<<",\"added_bytes\":"<<cost(d,best)<<",\"total_bytes\":"<<cost(d,best)+inner.size()<<",\"paid_score\":";
 pairjson(o,paid(bestI,cost(d,best)));o<<",\"raw_score\":";pairjson(o,bestI);o<<",\"raw_bits_display\":["<<setprecision(17)<<log2s(bestI.lo)<<","<<log2s(bestI.hi)<<"],\"tickets\":[";
 for(int j=0;j<M;j++){if(j)o<<",";o<<best.k[j];}o<<"],\"trace\":[";
 for(unsigned i=0;i<log.size();i++){auto&r=log[i];if(i)o<<",";o<<"{\"phase\":\""<<r.phase<<"\",\"gate\":"<<r.gate<<",\"ticket_bits\":"<<r.bits<<",\"active\":"<<r.active<<",\"added_bytes\":"<<r.bytes<<",\"relative\":";pairjson(o,r.Ival);o<<",\"raw_bits_display\":["<<log2s(r.Ival.lo)<<","<<log2s(r.Ival.hi)<<"],\"wall\":"<<r.wall<<",\"status\":\""<<r.status<<"\"}";}
 o<<"]}\n";o.flush();cerr<<"done "<<stop<<" best "<<best.g<<" "<<cost(d,best)<<endl;
}
