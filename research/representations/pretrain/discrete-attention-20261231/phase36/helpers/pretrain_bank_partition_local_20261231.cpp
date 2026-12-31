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
const I NEG=-(I(1)<<120);
int bits_for(const Z&n){assert(n>=1);if(n==1)return 0;Z v=n-1;return mpz_sizeinbase(v.get_mpz_t(),2);}
Z bell(int n){vector<Z>x(n+2),y(n+2);for(auto&v:x)v=1;for(int r=1;r<n;r++){for(int k=1;k<=n-r;k++)y[k]=k*x[k]+x[k+1];swap(x,y);}return x[1];}
int choose_bits(int n,int k){Z z;mpz_bin_uiui(z.get_mpz_t(),n,k);return bits_for(z);}
struct Option{Partition p;Sc gain;I upper;};
struct Local{int w;Option one,full,merge,split;};
struct Bk{uint32_t mask;Group g;Sc gain;};
Local local_class(Data&d,const Group&g,const vector<Sc>&old,uint64_t&cells,uint64_t&trans){
 int n=g.size();assert(n>1&&n<31);uint32_t N=1u<<n,full=N-1;vector<Bk>B;
 auto by=[&](uint32_t m,Group p){Sc h;if(p.size()>1){for(int q:p)h+=old[q];h=sub(h,d.score(p));}B.push_back({m,move(p),h});};
 for(int i=0;i<n;i++)by(1u<<i,{g[i]});for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)by((1u<<i)|(1u<<j),{g[i],g[j]});if(n>2)by(full,g);
 vector<vector<int>>inc(n);for(int i=0;i<(int)B.size();i++)for(int j=0;j<n;j++)if(B[i].mask>>j&1)inc[j].push_back(i);
 vector<I>L(N,NEG),H(N,NEG),M(N,NEG),MH(N,NEG);vector<int>ch(N,-1),mh(N,-1);L[0]=H[0]=0;
 for(uint32_t r=1;r<N;r++){int j=__builtin_ctz(r);for(int a:inc[j]){auto&b=B[a];if((r&b.mask)!=b.mask)continue;auto p=r^b.mask;I x=L[p]+b.gain.lo,y=H[p]+b.gain.hi;if(x>L[r]){L[r]=x;ch[r]=a;}H[r]=max(H[r],y);
  I ml=b.g.size()>1?L[p]:M[p],mu=b.g.size()>1?H[p]:MH[p];if(ml>NEG){x=ml+b.gain.lo;if(x>M[r]){M[r]=x;mh[r]=a;}MH[r]=max(MH[r],mu+b.gain.hi);}trans++;}cells++;}
 auto build=[&](uint32_t r,bool merged){Option o;while(r){int a=merged?mh[r]:ch[r];assert(a>=0);auto&b=B[a];o.p.push_back(b.g);o.gain+=b.gain;r^=b.mask;if(b.g.size()>1)merged=false;}return o;};
 Option one;for(int q:g)one.p.push_back({q});one.upper=0;Option all;all.p={g};for(int q:g)all.gain+=old[q];all.gain=sub(all.gain,d.score(g));all.upper=all.gain.hi;
 Option mer=build(full,true);mer.upper=MH[full];assert(mer.gain.lo==M[full]&&mer.p.size()<g.size());
 int first=-1;I lo=NEG,hi=NEG;for(int a:inc[0]){auto&b=B[a];if(b.mask==full)continue;auto r=full^b.mask;I x=L[r]+b.gain.lo,y=H[r]+b.gain.hi;if(x>lo){lo=x;first=a;}hi=max(hi,y);}assert(first>=0);
 auto&b=B[first];Option spl=build(full^b.mask,false);spl.p.push_back(b.g);spl.gain+=b.gain;spl.upper=hi;assert(spl.gain.lo==lo&&spl.p.size()>1);
 return {bits_for(bell(n)-1),move(one),move(all),move(mer),move(spl)};
}
struct Global{Partition p;Sc gain;I net_lo,net_hi;int selected_classes,local_bits,subset_bits,wire_extra,mode;uint64_t dp_cells;};
Global optimize_local(const vector<Local>&C,const Partition&singles,int K,int mode,int64_t S){
 int n=C.size(),W=8*(9+byte_width(K));size_t Q=(n+1)*8;vector<I>L(Q,NEG),H(Q,NEG),L1(Q),H1(Q);vector<uint8_t>choice((size_t)(n+1)*Q,255);L[0]=H[0]=0;uint64_t cells=0;
 for(int i=0;i<n;i++){auto&c=C[i];const Option&base=mode==3?c.one:c.full;const Option&edit=mode==3?c.merge:c.split;fill(L1.begin(),L1.end(),NEG);fill(H1.begin(),H1.end(),NEG);
  for(int k=0;k<=i;k++)for(int r=0;r<8;r++){size_t a=k*8+r;if(L[a]==NEG)continue;for(int v=0;v<2;v++){auto&o=v?edit:base;int b=v?c.w:0,k1=k+v,r1=(r+b)%8;size_t z=k1*8+r1;I x=L[a]+o.gain.lo-I(b)*S,y=H[a]+o.upper-I(b)*S;if(x>L1[z]){L1[z]=x;choice[(size_t)(i+1)*Q+z]=v;}H1[z]=max(H1[z],y);cells++;}}L.swap(L1);H.swap(H1);}
 I lo=NEG,hi=NEG;int K0=0,R0=0;for(int k=0;k<=n;k++){int cb=choose_bits(n,k);for(int r=0;r<8;r++){size_t z=k*8+r;if(L[z]==NEG)continue;int pad=(8-(r+cb)%8)%8,fee=(mode==3&&k==0)?0:W+cb+pad;I a=L[z]-I(fee)*S,b=H[z]-I(fee)*S;if(a>lo){lo=a;K0=k;R0=r;}hi=max(hi,b);}}
 Global out{singles,{},lo,hi,K0,0,choose_bits(n,K0),0,mode,cells};int k=K0,r=R0;
 for(int i=n;i>0;i--){int v=choice[(size_t)i*Q+k*8+r];assert(v<=1);auto&c=C[i-1];const Option&o=v?(mode==3?c.merge:c.split):(mode==3?c.one:c.full);out.gain+=o.gain;out.p.insert(out.p.end(),o.p.begin(),o.p.end());if(v){k--;r=(r-c.w%8+8)%8;out.local_bits+=c.w;}}
 assert(k==0&&r==0);out.wire_extra=(mode==3&&K0==0)?0:(W+(out.local_bits+out.subset_bits+7)/8*8)/8;assert(out.gain.lo-I(8)*out.wire_extra*S==lo);sort(out.p.begin(),out.p.end());check_partition(out.p,K);return out;
}
int main(int argc,char**argv){
 assert(argc==4);auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};
 Data d(argv[1],argv[2],argv[3]);int K=d.post.size();int64_t S=d.logs.S;cerr<<"PREP "<<d.ev.size()<<" "<<sec()<<endl;
 vector<Sc>old(K);Sc base;for(int q=0;q<K;q++){old[q]=d.score({q});base+=old[q];}cerr<<"IDENTITY "<<(double)base.bits<<" "<<sec()<<endl;
 auto cls=make_groups(d.cls);Partition singles;vector<Local>C;uint64_t dp=0,tr=0;for(auto&g:cls)if(g.size()==1)singles.push_back(g);else C.push_back(local_class(d,g,old,dp,tr));cerr<<"CLASSES "<<C.size()<<" "<<sec()<<endl;
 auto a=optimize_local(C,singles,K,3,S),b=optimize_local(C,singles,K,4,S);auto*best=a.net_lo>b.net_lo?&a:&b;struct rusage res;getrusage(RUSAGE_SELF,&res);
 cout<<setprecision(15)<<"{\"T\":"<<d.ev.size()<<",\"K\":"<<K<<",\"J\":"<<d.prior.size()<<",\"nontrivial_classes\":"<<C.size()<<",\"base_raw_bits\":"<<(double)base.bits<<",\"scale\":"<<S<<",\"local_dp_cells\":"<<dp<<",\"local_dp_transitions\":"<<tr<<",\"score_visits\":"<<d.scored_events<<",\"score_calls\":"<<d.score_calls<<",\"cache_hits\":"<<d.cache_hits<<",\"prep_sec\":"<<d.build_sec<<",\"full_sec\":"<<sec()<<",\"rss_kib\":"<<res.ru_maxrss<<",\"selected_mode\":"<<(best->net_lo>0?best->mode:-1)<<",\"arms\":[";
 for(int i=0;i<2;i++){auto&g=i?b:a;if(i)cout<<",";cout<<"{\"mode\":"<<g.mode<<",\"banks\":"<<g.p.size()<<",\"selected_classes\":"<<g.selected_classes<<",\"local_bits\":"<<g.local_bits<<",\"subset_bits\":"<<g.subset_bits<<",\"wire_extra\":"<<g.wire_extra<<",\"gain_bits\":"<<(double)g.gain.bits<<",\"raw_bits\":"<<(double)(base.bits-g.gain.bits)<<",\"gain_lo_scaled\":\""<<IntegerLogBounds::str(g.gain.lo)<<"\",\"gain_hi_scaled\":\""<<IntegerLogBounds::str(g.gain.hi)<<"\",\"net_lo_scaled\":\""<<IntegerLogBounds::str(g.net_lo)<<"\",\"menu_upper_net_scaled\":\""<<IntegerLogBounds::str(g.net_hi)<<"\",\"global_dp_cells\":"<<g.dp_cells<<",\"groups\":";print_groups(g.p);cout<<"}";}cout<<"]}"<<endl;
}