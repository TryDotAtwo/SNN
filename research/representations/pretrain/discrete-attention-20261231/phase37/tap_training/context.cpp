// Compile together with token_chunk_fit.cpp (or fit.cpp in isolated run).
#define main generic_tap_fit
#include "fit.cpp"
#undef main
struct Occ{uint32_t t,edge,b,pred;};
struct Choice{uint32_t q=0,id=0;int gate=0;I raw{{0,0},{0,0}};int inlinebytes=0;};
S shift(S a,int64_t b){if(a.m)a.e+=b;return a;}
S power(S a,uint64_t n,int dir){S r=num(1);while(n){if(n&1)r=mul(r,a,dir);n>>=1;if(n)a=mul(a,a,dir);}return r;}
struct GatePowers{
 vector<array<vector<S>,2>> inv; // gate, lo/hi, power
 int maxb;
 GatePowers(int b):inv(256),maxb(b){
  for(int g=1;g<256;g++)for(int d=0;d<2;d++){
   int r=d?1:-1;auto &v=inv[g][d];v.resize(b+1);v[0]=num(1);S f=num(1-g/256.);
   S x=divi(num(1),f,r);for(int i=1;i<=b;i++)v[i]=mul(v[i-1],x,r);
  }
 }
};
S sparse_score(const Data&d,const vector<Occ>&v,uint64_t N,int g,const GatePowers&gp,int dir){
 vector<S> z(v.size()+1);z[0]=num(1);S w=num(g/256.);
 const auto&invf=gp.inv[g][dir>0];for(size_t i=0;i<v.size();i++){
  const Occ&o=v[i];const Edge&e=d.edges[o.edge];S inv=dir<0?e.inv.lo:e.inv.hi;
  S r=mul(mul(w,inv,dir),invf[o.b],dir);
  z[i+1]=add(z[i],mul(z[o.pred],r,dir),dir);
 }return mul(power(num(1-g/256.),N,dir),z.back(),dir);
}
I joint(const Data&d,const vector<uint32_t>&q,const vector<Choice>&rules){
 unordered_map<uint32_t,Choice>A;for(auto&r:rules)if(r.gate){if(!A.emplace(r.q,r).second)throw runtime_error("duplicate q");}
 auto score=[&](int dir){
 vector<S>a(d.T+1);a[0]=num(1);
 for(int t=0;t<d.T;t++){S at=a[t];auto it=d.bd[t]?A.find(q[t]):A.end();int g=it==A.end()?0:it->second.gate;
  a[t+1]=add(a[t+1],g?mul(at,num(1-g/256.),dir):at,dir);
  if(g){S w=num(g/256.);for(uint64_t i=d.row[t];i<d.row[t+1];i++){auto&e=d.edges[i];if(e.id!=it->second.id)continue;
   a[e.end]=add(a[e.end],mul(mul(at,w,dir),dir<0?e.inv.lo:e.inv.hi,dir),dir);}}
 }return a.back();};return {score(-1),score(1)};
}
// Three exact encodings of the same causal q->(g,chunk) law.
string encode(const Data&d,vector<Choice>r,const string&inner,int mode){
 sort(r.begin(),r.end(),[](const Choice&a,const Choice&b){return a.q<b.q;});
 if(r.empty())return inner;
 if(r.size()>65535)throw runtime_error("rule count");
 ostringstream f(ios::binary);f.write("TAP2",4);u32(f,inner.size());f.write(inner.data(),inner.size());f.put(mode);u16(f,r.size());
 auto token=[&](uint32_t id){varint(f,d.tok[id].size());f.write(d.tok[id].data(),d.tok[id].size());};
 if(mode==0){for(auto&e:r){varint(f,e.q);f.put(e.gate);token(e.id);}}
 else{
  // Canonical dictionary order: descending number of uses then token ID;
  // shortest varuint IDs assigned largest multiplicities globally.
  map<unsigned,unsigned>cnt;for(auto&e:r)cnt[e.id]++;
  vector<unsigned>ids;for(auto[z,n]:cnt)ids.push_back(z);
  sort(ids.begin(),ids.end(),[&](int a,int b){return cnt[a]>cnt[b]||(cnt[a]==cnt[b]&&a<b);});
  map<unsigned,unsigned>index;varint(f,ids.size());for(unsigned j=0;j<ids.size();j++)index[ids[j]]=j,token(ids[j]);
  if(mode==1){for(auto&e:r){varint(f,e.q);f.put(e.gate);varint(f,index[e.id]);}}
  else if(mode==2){uint64_t Q=uint64_t(r.back().q)+1;varint(f,Q);size_t j=0;for(uint64_t q=0;q<Q;q++){
   if(j<r.size()&&r[j].q==q){varint(f,index[r[j].id]+1);f.put(r[j].gate);j++;}else varint(f,0);}
  }else throw runtime_error("encoding");
 }
 return f.str();
}
pair<string,int> bestwire(const Data&d,const vector<Choice>&r,const string&inner){
 string best=encode(d,r,inner,0);int mode=0;
 for(int m=1;m<=2;m++){string z=encode(d,r,inner,m);if(z.size()<best.size())best=move(z),mode=m;}
 return {best,mode};
}
int fee(const Data&d,unsigned q,unsigned id){return varsize(q)+1+varsize(d.tok[id].size())+d.tok[id].size();}
bool better(const Choice&a,const Choice&b,int fee_a,int fee_b){
 return cmp(shift(a.raw.lo,-8ll*fee_a),shift(b.raw.lo,-8ll*fee_b))>0;
}
vector<Choice> choose_inline(const vector<Choice>&r,int cap){
 // Exact additive surrogate knapsack (binary64 display), not true joint likelihood.
 vector<Choice>c;for(auto&e:r)if(e.gate&&cmp(shift(e.raw.lo,-8ll*e.inlinebytes),num(1))>0)c.push_back(e);
 int total=0;for(auto&e:c)total+=e.inlinebytes;if(total<=cap)return c;
 vector<double>a(cap+1);vector<uint8_t>keep(size_t(c.size())*(cap+1));for(size_t i=0;i<c.size();i++){
  auto&e=c[i];int b=e.inlinebytes;double val=log2s(e.raw.lo)-8*b;
  for(int j=cap;j>=b;j--){double v=a[j-b]+val;if(v>a[j]){a[j]=v;keep[i*(cap+1)+j]=1;}}
 }
 vector<Choice>out;int j=cap;for(int64_t i=int64_t(c.size())-1;i>=0;i--)if(keep[i*(cap+1)+j]){out.push_back(c[i]);j-=c[i].inlinebytes;}return out;
}
vector<Choice> choose_dict(const Data&d,const vector<Choice>&c,int cap){
 // Constant conservative dictionary index width; select one independent
 // raw-gain proposal per q, group by token. Every selected group pays its
 // dictionary entry and all selected rows. Exact for this additive
 // conservative-fee unconstrained surrogate. If capacity binds, defer this
 // proposal (inline capacity DP remains). Header reserve includes
 // worst allowed dictionary-count varint (num proposed tokens).
 map<unsigned,vector<Choice>>groups;unsigned maxid=d.tok.size();int idfee=varsize(maxid);
 for(auto&e:c)if(e.gate&&cmp(shift(e.raw.lo,-8ll*(varsize(e.q)+1+idfee)),num(1))>0)groups[e.id].push_back(e);
 cap-=varsize(groups.size());if(cap<0)return {};
 // Each group holds its cost-optimal subset and allowance curve. In this
 // actual q ABI q<2^14, row cost in a group differs by at most one byte;
 // no dependence on this for generic correctness.
 struct Group {vector<Choice> v; vector<int> costs;vector<double> vals;};
 vector<Group>G;
 int total=0;
 for(auto &kv:groups){
  auto&v=kv.second;int dc=varsize(d.tok[kv.first].size())+d.tok[kv.first].size();
  double sum=0;int cst=dc;for(auto&e:v){int x=varsize(e.q)+1+idfee;cst+=x;sum+=log2s(e.raw.lo)-8*x;}
  if(sum>8*dc){total+=cst;G.push_back({v,{},{}});}
 }
 if(total<=cap){vector<Choice>out;for(auto&g:G)out.insert(out.end(),g.v.begin(),g.v.end());return out;}
 // If cap binds, use exact additive inline knapsack as the nonduplicating
 // fallback rather than unbounded grouped-code optimization. Dictionary
 // proposal may be deferred, not excluded.
 return {};
}
bool same_rules(vector<Choice>a,vector<Choice>b){
 auto f=[](auto&x,auto&y){return x.q<y.q;};sort(a.begin(),a.end(),f);sort(b.begin(),b.end(),f);
 if(a.size()!=b.size())return false;for(unsigned i=0;i<a.size();i++)if(a[i].q!=b[i].q||a[i].id!=b[i].id||a[i].gate!=b[i].gate)return false;return true;
}
int main(int argc,char**argv){
 if(argc!=9)return 1;
 auto start=Clock::now();Data d(argv[1],argv[2],argv[3]);string inner=load(argv[4]);int cap=stoi(argv[8])-inner.size();double budget=stod(argv[7]);
 ifstream f(argv[2],ios::binary);if(readn<uint64_t>(f)!=uint64_t(d.T))throw runtime_error("T");
 vector<uint32_t>q(d.T);uint32_t Q=0;for(int t=0;t<d.T;t++){q[t]=readn<uint32_t>(f);if(d.bd[t]!=readn<uint8_t>(f))throw runtime_error("boundary");readn<double>(f);readn<double>(f);Q=max(Q,q[t]+1);}
 vector<uint64_t>N(Q);for(int t=0;t<d.T;t++)if(d.bd[t])N[q[t]]++;
 map<uint64_t,vector<Occ>>pairs;int maxb=0;
 for(int t=0;t<d.T;t++)for(uint64_t i=d.row[t];i<d.row[t+1];i++){
  const auto&e=d.edges[i];uint32_t b=0;for(uint32_t u=t;u<e.end;u++)b+=d.bd[u]&&q[u]==q[t];
  uint64_t key=(uint64_t(q[t])<<32)|e.id;pairs[key].push_back({uint32_t(t),uint32_t(i),b,0});maxb=max<int>(maxb,b);}
 GatePowers gp(maxb);double prep=seconds(start);
 vector<Choice>inlinebest(Q),rawbest(Q);vector<S>upper(Q);uint64_t tests=0,skipped=0,positive_derivative=0,negative_derivative=0,pairs_done=0;
 uint64_t pos_raw=0,pos_inline=0;double best_est=0;
 for(auto&kv:pairs){
  if(seconds(start)>=budget){cerr<<"budget stop before all pairs"<<endl;break;}
  unsigned q=kv.first>>32,id=unsigned(kv.first);auto&v=kv.second;
  uint64_t c=0;size_t pred=0;I sum{};uint32_t last=0;
  for(size_t i=0;i<v.size();i++){auto&o=v[i];auto&e=d.edges[o.edge];if(e.end<last)throw runtime_error("unsorted ends");last=e.end;
   while(pred<i&&d.edges[v[pred].edge].end<=o.t)pred++;o.pred=pred;c+=o.b;
   sum.lo=add(sum.lo,e.inv.lo,-1);sum.hi=add(sum.hi,e.inv.hi,1);}
  if(cmp(sum.lo,num(N[q]))>0)positive_derivative++;else if(cmp(sum.hi,num(N[q]))<=0)negative_derivative++;
  uint64_t u=N[q]>c?N[q]-c:0,m=v.size();int gmax=min<uint64_t>(255,(256*m+(m+u)-1)/(m+u));skipped+=255-gmax;
  Choice top;top.q=q;top.id=id;top.inlinebytes=fee(d,q,id);S topup{};
  for(int g=1;g<=gmax;g++){
   I r={sparse_score(d,v,N[q],g,gp,-1),sparse_score(d,v,N[q],g,gp,1)};tests++;
   if(cmp(r.lo,top.raw.lo)>0)top.raw=r,top.gate=g;
   if(cmp(r.hi,topup)>0)topup=r.hi;
  }
  if(cmp(top.raw.lo,num(1))>0)pos_raw++;
  if(cmp(shift(top.raw.lo,-8ll*top.inlinebytes),num(1))>0)pos_inline++;
  if(better(top,inlinebest[q],top.inlinebytes,inlinebest[q].inlinebytes))inlinebest[q]=top;
  if(better(top,rawbest[q],0,0))rawbest[q]=top;
  S up=shift(topup,-8ll*top.inlinebytes);if(cmp(up,upper[q])>0)upper[q]=up;
  pairs_done++;
 }
 cerr<<"pairs "<<pairs_done<<"/"<<pairs.size()<<" tests "<<tests<<" safe-gate skips "<<skipped<<" positive-raw "<<pos_raw<<" positive-inline "<<pos_inline<<" @ "<<seconds(start)<<endl;
 // Two meaningfully different physical encodings, both predeclared:
 // direct inline capacity knapsack vs shared-token group proposal.
 vector<pair<string,vector<Choice>>> candidates;
 candidates.push_back({"inline",choose_inline(inlinebest,cap-11)});
 auto dict=choose_dict(d,rawbest,cap-11);
 if(!dict.empty()&&!same_rules(dict,candidates[0].second))candidates.push_back({"dictionary",dict});
 string best=inner;I bestI={num(1),num(1)};int bestmode=-1;vector<Choice>bestrows;
 struct Rec{string name;int n,mode,bytes;I raw;double surrogate;string status;};
 vector<Rec>trace;
 for(auto &p:candidates){
  if(p.second.empty())continue;auto w=bestwire(d,p.second,inner);int bytes=w.first.size()-inner.size();
  if(bytes>cap){cerr<<"candidate exceeds cap"<<endl;continue;}
  double surrogate=0;for(auto&x:p.second)surrogate+=log2s(x.raw.lo);I r=joint(d,q,p.second);I pay=paid(r,bytes),old=paid(bestI,best.size()-inner.size());
  string status="unresolved";if(cmp(pay.lo,old.hi)>0){best=w.first;bestI=r;bestrows=p.second;bestmode=w.second;status="strict_paid_accept";}
  else if(cmp(pay.hi,old.lo)<=0)status="no_paid_gain";
  trace.push_back({p.first,int(p.second.size()),w.second,bytes,r,surrogate,status});
  cerr<<p.first<<" q "<<p.second.size()<<" mode "<<w.second<<" ext "<<bytes<<" independent raw "<<surrogate<<" joint raw "<<log2s(r.lo)<<" paid "<<log2s(pay.lo)<<" "<<status<<endl;
 }
 // If the selected joint proposal was not safe, exact one-rule fallback
 // uses the best single q certificate accounting full header, without
 // additional full corpus scan. Cross-check a single winner against joint DP.
 Choice one;for(auto&r:inlinebest)if(r.gate&&better(r,one,r.inlinebytes,one.inlinebytes))one=r;
 if(one.gate){vector<Choice>single={one};auto w=bestwire(d,single,inner);int bytes=w.first.size()-inner.size();I p=paid(one.raw,bytes),old=paid(bestI,best.size()-inner.size());
  I check=joint(d,q,single);
  if(cmp(check.lo,one.raw.hi)>0||cmp(one.raw.lo,check.hi)>0)throw runtime_error("sparse vs joint");
  if(cmp(p.lo,old.hi)>0){best=w.first;bestI=one.raw;bestrows=single;bestmode=w.second;}
  trace.push_back({"single_crosscheck",1,w.second,bytes,one.raw,log2s(one.raw.lo),cmp(p.lo,num(1))>0?"positive":"not_cert_positive"});
 }
 ofstream out(argv[6],ios::binary);out.write(best.data(),best.size());out.close();
 ofstream o(argv[5]);o<<"{\"T\":"<<d.T<<",\"Q\":"<<Q<<",\"pairs\":"<<pairs.size()<<",\"pairs_done\":"<<pairs_done<<",\"gate_tests\":"<<tests<<",\"gate_pruned\":"<<skipped<<",\"positive_derivative\":"<<positive_derivative<<",\"nonpositive_derivative\":"<<negative_derivative<<",\"positive_raw_pairs\":"<<pos_raw<<",\"positive_inline_pairs\":"<<pos_inline<<",\"max_same_q_visits_per_edge\":"<<maxb<<",\"prep_seconds\":"<<prep<<",\"wall_seconds\":"<<seconds(start)<<",\"mode\":"<<bestmode<<",\"rules\":"<<bestrows.size()<<",\"added_bytes\":"<<best.size()-inner.size()<<",\"total_bytes\":"<<best.size()<<",\"raw_score\":";
 pairjson(o,bestI);o<<",\"raw_bits_display\":["<<setprecision(17)<<log2s(bestI.lo)<<","<<log2s(bestI.hi)<<"],\"selected\":[";
 sort(bestrows.begin(),bestrows.end(),[](auto&a,auto&b){return a.q<b.q;});
 for(unsigned i=0;i<bestrows.size();i++){auto&r=bestrows[i];if(i)o<<",";o<<"["<<r.q<<","<<r.id<<","<<r.gate<<"]";}
 o<<"],\"trace\":[";
 for(unsigned i=0;i<trace.size();i++){auto&r=trace[i];if(i)o<<",";o<<"{\"phase\":\""<<r.name<<"\",\"n\":"<<r.n<<",\"mode\":"<<r.mode<<",\"added_bytes\":"<<r.bytes<<",\"surrogate_raw_bits\":"<<r.surrogate<<",\"raw_score\":";pairjson(o,r.raw);o<<",\"raw_bits_display\":["<<log2s(r.raw.lo)<<","<<log2s(r.raw.hi)<<"],\"status\":\""<<r.status<<"\"}";}
 o<<"]}\n";o.flush();
 cerr<<"done "<<seconds(start)<<" rules "<<bestrows.size()<<" added "<<best.size()-inner.size()<<" raw "<<log2s(bestI.lo)<<endl;
}
