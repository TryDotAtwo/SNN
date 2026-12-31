// Exact APQ bank-set scorer, immutable raw route and exogenous global/PPM law.
#include "integer_log_bounds.h"
#define main old_apq_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
using I=__int128_t;using Group=vector<int>;using Partition=vector<Group>;
struct Event{uint32_t q,global_y;uint8_t y;U b;};
struct Sc{long double bits=0;I lo=0,hi=0;Sc&operator+=(const Sc&o){bits+=o.bits;lo+=o.lo;hi+=o.hi;return *this;}};
Sc sub(Sc a,const Sc&b){return {a.bits-b.bits,a.lo-b.hi,a.hi-b.lo};}
struct Co0{Z A,L,G,D0;};
struct Data{
 Base B;Model m;IntegerLogBounds logs;vector<Event>ev;vector<vector<Rat>>pp;vector<vector<int>>post;vector<int>cls;vector<Co0>co;vector<uint8_t>prior;map<Group,Sc>cache;
 uint64_t scored_events=0,score_calls=0,cache_hits=0,post_merge_visits=0;double build_sec=0;
 Data(string cp,string abi,string raw):B(abi,Model(cp).base),m(cp),logs(12,12),post(B.K+1),cls(B.K+1){
  auto t=chrono::steady_clock::now();assert(m.round_D==256);for(int q=0;q<=B.K;q++)cls[q]=B.cls(q);
  vector<unique_ptr<ppm_native::PPM>>P;
  for(auto&e:m.e){prior.push_back(e.k);if(e.g==2){P.push_back(make_unique<ppm_native::PPM>((size_t)e.slots*12,e.a));pp.emplace_back();co.push_back({});}
   else{int s=max(0,-e.a);if(e.g==1)s=max(s,-e.b);Z A=Z(1)<<(e.a+s),L=Z(1)<<(64+s),G=e.g==1?Z(1)<<(64+e.b+s):Z(0);co.push_back({A,L,G,A<<64});}}
  ifstream in(raw,ios::binary);assert(in.good());vector<uint8_t>tape;array<uint32_t,256>C{};int q=B.K;
  for(int y;(y=in.get())>=0;){assert(tape.size()<UINT32_MAX);int t=tape.size();ev.push_back({(uint32_t)q,C[y],(uint8_t)y,B.num(q,y)});post[q].push_back(t);
   for(size_t j=0;j<P.size();j++)pp[j].push_back(ppm_scalar(*P[j],tape,y));tape.push_back(y);C[y]++;for(auto&z:P)z->observe(tape,tape.size()-1);q=B.go(q,y);}
  assert(!ev.empty());build_sec=chrono::duration<double>(chrono::steady_clock::now()-t).count();
 }
 vector<int>gather(const Group&g){
  vector<int>a;if(g.size()==1)return post[g.front()];
  if(g.size()==2){auto&x=post[g[0]],&y=post[g[1]];a.resize(x.size()+y.size());merge(x.begin(),x.end(),y.begin(),y.end(),a.begin());post_merge_visits+=a.size();return a;}
  size_t n=0;for(int q:g)n+=post[q].size();a.reserve(n);for(int q:g)a.insert(a.end(),post[q].begin(),post[q].end());sort(a.begin(),a.end());post_merge_visits+=a.size();return a;
 }
 struct State{uint32_t n=0;array<uint32_t,256>C{};vector<uint8_t>w;State(vector<uint8_t>v):w(move(v)){}};
 pair<Z,Z>step(State&s,int t){
  auto&e=ev[t];int J=m.e.size();vector<Rat>R;R.reserve(J);Z den=1;
  for(int j=0;j<J;j++){auto&p=m.e[j];if(p.g==2)R.push_back(pp[p.ppm][t]);else{auto&c=co[j];R.push_back({c.A*e.b+c.L*s.C[e.y]+c.G*e.global_y,c.D0+c.L*s.n+c.G*t});}den=lcmz(den,R.back().d);}
  vector<Z>f(J);Z total=0;for(int j=0;j<J;j++){f[j]=Z(s.w[j])*R[j].n*(den/R[j].d);total+=f[j];assert(f[j]>0);}
  int M=257-J,sum=0;vector<int>z(J);for(int j=0;j<J;j++){Z n=f[j]*M,r;mpz_cdiv_q(r.get_mpz_t(),n.get_mpz_t(),total.get_mpz_t());z[j]=r.get_ui();sum+=z[j];}assert(sum<=256);
  while(sum<256){int best=0;for(int j=1;j<J;j++)if(Z(z[j])*f[best]<Z(z[best])*f[j])best=j;z[best]++;sum++;}
  for(int j=0;j<J;j++){assert(z[j]>0&&z[j]<256);s.w[j]=z[j];}s.n++;s.C[e.y]++;return {move(total),den*256};
 }
 Sc uncached(const Group&g){auto T=gather(g);State s(prior);Sc out;for(int t:T){auto[n,d]=step(s,t);auto a=logs.bound(n),b=logs.bound(d);out.lo+=b.first-a.second;out.hi+=b.second-a.first;out.bits+=l2z(d)-l2z(n);}scored_events+=T.size();score_calls++;return out;}
 Sc score(Group g){sort(g.begin(),g.end());auto v=cache.find(g);if(v!=cache.end()){cache_hits++;return v->second;}Sc x=uncached(g);cache.emplace(move(g),x);return x;}
};
Partition make_groups(const vector<int>&L){map<int,Group>G;for(int q=0;q<(int)L.size();q++)G[L[q]].push_back(q);Partition z;for(auto&p:G)z.push_back(move(p.second));sort(z.begin(),z.end());return z;}
int byte_width(size_t K){int w=0;do{w++;K>>=8;}while(K);return w;}
void check_partition(const Partition&G,int K){vector<int>n(K);for(auto&S:G){assert(!S.empty());for(int q:S){assert(q>=0&&q<K);n[q]++;}}assert(all_of(n.begin(),n.end(),[](int z){return z==1;}));}
void print_groups(const Partition&G){cout<<"[";bool first=true;for(auto&S:G)if(S.size()>1){if(!first)cout<<",";first=false;cout<<"[";for(size_t i=0;i<S.size();i++){if(i)cout<<",";cout<<S[i];}cout<<"]";}cout<<"]";}

vector<int> default_map(const vector<int>&cls,int mode){int K=cls.size();vector<int>D(K);if(mode==0)iota(D.begin(),D.end(),0);else if(mode==1){map<int,int>M;for(int q=0;q<K;q++){M.emplace(cls[q],q);D[q]=M.at(cls[q]);}}return D;}
struct Price{size_t bytes,overrides;int mode;};
Price price(const Partition&G,const vector<int>&cls){size_t K=cls.size();if(G.size()==K)return {0,0,-1};int w=byte_width(K);Price best{SIZE_MAX,0,-1};for(int m=0;m<3;m++){auto D=default_map(cls,m);size_t ov=0;for(auto&S:G){map<int,int>C;for(int q:S)C[D[q]]++;int n=0;for(int q:S)n=max(n,C[q]);ov+=S.size()-n;}size_t cost=9+w+2*w*ov;if(cost<best.bytes)best={cost,ov,m};}return best;}
struct Prop{int a,b;double key;size_t work;};struct Candidate{Group g;Sc gain;};
int main(int argc,char**argv){
 assert(argc==5);auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};
 Data d(argv[1],argv[2],argv[3]);int K=d.post.size();size_t budget=stoull(argv[4]);int64_t S=d.logs.S;I pairfee=I(16*byte_width(K))*S;size_t T=d.ev.size();
 Partition id;vector<Sc>old(K);Sc base;for(int q=0;q<K;q++){id.push_back({q});old[q]=d.score({q});base+=old[q];}
 auto cls=make_groups(d.cls);Group all(K);iota(all.begin(),all.end(),0);Partition glob{all};Sc class_gain;vector<Candidate>Cand;
 auto comp=[&](const Group&g){Sc a;for(int q:g)a+=old[q];return sub(a,d.score(g));};uint64_t sn=0,sw=0;
 for(auto&g:cls){if(g.size()>1){auto z=comp(g);class_gain+=z;Cand.push_back({g,z});}for(size_t i=0;i<g.size();i++)for(size_t j=i+1;j<g.size();j++){Group p{g[i],g[j]};Cand.push_back({p,comp(p)});sn++;sw+=d.post[g[i]].size()+d.post[g[j]].size();}}
 Sc global_gain=sub(base,d.score(all));Partition refined;Sc refined_gain;I lower=0,upper=0;uint64_t cells=0,tr=0;
 for(auto&g:cls){int n=g.size();if(n==1){refined.push_back(g);continue;}assert(n<31);uint32_t N=1u<<n,full=N-1;struct Bk{uint32_t mask;Group g;Sc gain;I cost;};vector<Bk>B;
  auto add=[&](uint32_t m,Group p){auto h=comp(p);if(p.size()==1)h=Sc{};int changed=find(p.begin(),p.end(),g[0])==p.end()?p.size():0;B.push_back({m,move(p),h,pairfee*changed});};
  for(int i=0;i<n;i++)add(1u<<i,{g[i]});for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)add((1u<<i)|(1u<<j),{g[i],g[j]});if(n>2)add(full,g);
  vector<vector<int>>inc(n);for(int i=0;i<(int)B.size();i++)for(int j=0;j<n;j++)if(B[i].mask>>j&1)inc[j].push_back(i);vector<I>L(N),H(N);vector<int>ch(N,-1);
  for(uint32_t r=1;r<N;r++){int j=__builtin_ctz(r);bool seen=false;I lo=0,hi=0;for(int a:inc[j]){auto&b=B[a];if((r&b.mask)!=b.mask)continue;auto p=r^b.mask;I x=L[p]+b.gain.lo-b.cost,y=H[p]+b.gain.hi-b.cost;if(!seen||x>lo){lo=x;ch[r]=a;}if(!seen||y>hi)hi=y;seen=true;tr++;}assert(seen);L[r]=lo;H[r]=hi;cells++;}
  lower+=L[full];upper+=H[full];for(uint32_t r=full;r;){auto&b=B[ch[r]];refined.push_back(b.g);refined_gain+=b.gain;r^=b.mask;}}
 vector<Prop>P;uint64_t cn=0,excluded=0,ce=0;for(int a=0;a<K;a++)if(d.post[a].size())for(int b=a+1;b<K;b++)if(d.cls[a]!=d.cls[b]&&d.post[b].size()){cn++;I up=old[a].hi+old[b].hi-pairfee;if(up<=0){excluded++;continue;}size_t n=d.post[a].size()+d.post[b].size();P.push_back({a,b,(double)up/(double)n,n});}
 sort(P.begin(),P.end(),[](auto&a,auto&b){if(a.key!=b.key)return a.key>b.key;return tie(a.a,a.b)<tie(b.a,b.b);});size_t cw=0;for(auto&p:P){if(p.work>budget-cw)continue;Group g{p.a,p.b};Cand.push_back({g,comp(g)});cw+=p.work;ce++;if(cw>=budget)break;}
 sort(Cand.begin(),Cand.end(),[&](auto&a,auto&b){I x=a.gain.lo-pairfee*(a.g.size()-1),y=b.gain.lo-pairfee*(b.g.size()-1);if(x!=y)return x>y;return a.g<b.g;});vector<bool>used(K);Partition batch;Sc batch_gain;size_t positive=0,rawpositive=0;
 for(auto&c:Cand){if(c.gain.lo>0)rawpositive++;if(c.gain.lo-pairfee*(c.g.size()-1)<=0)continue;positive++;if(any_of(c.g.begin(),c.g.end(),[&](int q){return used[q];}))continue;for(int q:c.g)used[q]=true;batch.push_back(c.g);batch_gain+=c.gain;}for(int q=0;q<K;q++)if(!used[q])batch.push_back({q});
 struct Arm{string name;Partition g;Sc gain;};vector<Arm>arms{{"identity",id,{}},{"base_class",cls,class_gain},{"global",glob,global_gain},{"class_refined",refined,refined_gain},{"disjoint_general",batch,batch_gain}};
 I lb=0;int best=0;for(int i=1;i<(int)arms.size();i++){I z=arms[i].gain.lo-I(8)*price(arms[i].g,d.cls).bytes*S;if(z>lb){lb=z;best=i;}}
 struct rusage res;getrusage(RUSAGE_SELF,&res);cout<<setprecision(15)<<"{\"T\":"<<T<<",\"K\":"<<K<<",\"J\":"<<d.prior.size()<<",\"classes\":"<<cls.size()<<",\"same_pairs\":"<<sn<<",\"same_affected_events\":"<<sw<<",\"cross_candidates\":"<<cn<<",\"cross_identity_fee_excluded\":"<<excluded<<",\"cross_evaluated\":"<<ce<<",\"cross_affected_events\":"<<cw<<",\"positive_paid_tested_blocks\":"<<positive<<",\"positive_raw_tested_blocks\":"<<rawpositive<<",\"dp_cells\":"<<cells<<",\"dp_transitions\":"<<tr<<",\"refinement_class_default_priced_gap_scaled\":\""<<IntegerLogBounds::str(upper-lower)<<"\",\"score_visits\":"<<d.scored_events<<",\"score_calls\":"<<d.score_calls<<",\"scale\":"<<S<<",\"base_raw_bits\":"<<(double)base.bits<<",\"full_sec\":"<<sec()<<",\"rss_kib\":"<<res.ru_maxrss<<",\"selected\":\""<<arms[best].name<<"\",\"arms\":[";
 for(size_t i=0;i<arms.size();i++){auto&a=arms[i];auto p=price(a.g,d.cls);I fee=I(8)*p.bytes*S;if(i)cout<<",";cout<<"{\"name\":\""<<a.name<<"\",\"banks\":"<<a.g.size()<<",\"wire_extra\":"<<p.bytes<<",\"gain_bits\":"<<(double)a.gain.bits<<",\"gain_lo_scaled\":\""<<IntegerLogBounds::str(a.gain.lo)<<"\",\"gain_hi_scaled\":\""<<IntegerLogBounds::str(a.gain.hi)<<"\",\"net_lo_scaled\":\""<<IntegerLogBounds::str(a.gain.lo-fee)<<"\",\"net_hi_scaled\":\""<<IntegerLogBounds::str(a.gain.hi-fee)<<"\"}";}cout<<"]}"<<endl;
}
