// Exact tied low-bit coupled state expert, CPU reference compiler.
// Raw teacher-forced bit law, same gate/base for all alternatives.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <gmpxx.h>
#include <map>
#include <unordered_map>
using namespace std;using cpp_int=mpz_class;using U=uint64_t;
struct Event{uint8_t ctx,y,b,reset;};struct Row{uint8_t op,a[2],lab;};
static int bit(U x,int i){return (x>>i)&1;}static int cb(int x){return __builtin_popcountll(x);}
static int ceilbits(int h){int t=0;while((1<<t)<h)++t;return t;}
static cpp_int powi(uint64_t a,uint64_t b){cpp_int r;mpz_ui_pow_ui(r.get_mpz_t(),(unsigned long)a,(unsigned long)b);return r;}
// Certified interval for ln(n): range reduce to [1,2), z<=1/3,
// fixed-point interval bounds for atanh series. 60 fraction bits fit
// in signed 128-bit sums/products for this ABI (N<2^24 and counts<2^64).
using I=__int128_t;static constexpr I SCALE=I(1)<<60;
struct IV{I l,h;};
static I ceildiv(I a,I b){return (a+b-1)/b;}
static IV atanh2(uint64_t a,uint64_t b){IV z{SCALE*a/b,ceildiv(SCALE*a,b)};IV z2{z.l*z.l/SCALE,ceildiv(z.h*z.h,SCALE)},p=z;I lo=0,hi=0; // z <= 1/3
 // 9^L >= 8^L, L=ceil(60/3)+1; omitted tail < one scale unit.
 for(int k=0;k<21;++k){lo+=2*p.l/(2*k+1);hi+=ceildiv(2*p.h,2*k+1);p={p.l*z2.l/SCALE,ceildiv(p.h*z2.h,SCALE)};}return {lo,hi+1};}
static IV ilog(uint64_t n){if(!n)throw runtime_error("zero numerator");static unordered_map<uint64_t,IV>cache;auto it=cache.find(n);if(it!=cache.end())return it->second;int e=63-__builtin_clzll(n);uint64_t v=U(1)<<e;static IV ln2=atanh2(1,3);IV a=atanh2(n-v,n+v);a={a.l+e*ln2.l,a.h+e*ln2.h};cache.emplace(n,a);return a;}
static bool ratio_pos(const map<uint64_t,int64_t>&d){I l=0,h=0;for(auto [v,n]:d)if(n){auto z=ilog(v);if(n>0){l+=I(n)*z.l;h+=I(n)*z.h;}else{l+=I(n)*z.h;h+=I(n)*z.l;}}if(l>0)return true;if(h<=0)return false;cpp_int a=1,b=1;for(auto [v,n]:d)if(n>0)a*=powi(v,n);else if(n<0)b*=powi(v,-n);return a>b;}

struct Eval{vector<int64_t> h;long double gain=0;uint64_t local=0,edge=0,times=0;int vmin=0,vmax=0;};
struct Model{
 vector<Event>X;int H,K=16,g=255,cap,w;size_t T;vector<Row> R;vector<U>S;vector<uint8_t>V,head,nxt;array<vector<uint32_t>,16>P;vector<long double>L;
 uint64_t replay=0,cand_calls=0,cand_edges=0,candidates=0,commits=0;
 Model(vector<Event>x,int bytes):X(move(x)),cap(bytes){T=X.size();H=0;for(int j=1;j<=64;++j)if(6+(K*j*(6+2*ceilbits(j))+7)/8<=cap)H=j;if(!H)throw runtime_error("cap cannot hold one bank");w=ceilbits(H);R.resize(H*K);S.resize(T);V.resize(T);head.resize(T*H);nxt.resize(T*H);for(size_t t=0;t<T;++t){if(X[t].ctx>=K||X[t].b==0)throw runtime_error("bad events");P[X[t].ctx].push_back(t);}for(int k=0;k<K;++k)for(int h=0;h<H;++h){Row&a=R[k*H+h];a.op=(h+k)%16;a.a[0]=(h+1)%H;a.a[1]=(h+H-1)%H;a.lab=(h%2)?1:2;}table();}
 int at(int b,int v)const{return b*(H+1)+v;}
 uint64_t num(int b,int v,int gg)const{return uint64_t(256-gg)*(2*H+2)*b+uint64_t(gg)*256*(1+2*v);}
 void table(){L.resize(256*(H+1));for(int b=1;b<256;++b)for(int v=0;v<=H;++v)L[at(b,v)]=log2l((long double)num(b,v,g)/(256.L*256.L*(2*H+2)));}
 static int output(Row r,U prev,int j){int a=bit(prev,j),b=bit(prev,r.a[a]);return (r.op>>(2*a+b))&1;}
 int vote(Row r,int st,int y)const{return ((r.lab>>st)&1)==y;}
 void forward(){U prev=0;fill(head.begin(),head.end(),255);for(size_t t=0;t<T;++t){if(X[t].reset)prev=0;int k=X[t].ctx,y=X[t].y,v=0;U state=0;for(int j=0;j<H;++j){auto r=R[k*H+j];int a=bit(prev,j),src=r.a[a],z=output(r,prev,j);state|=U(z)<<j;v+=vote(r,z,y);nxt[t*H+j]=head[t*H+src];head[t*H+src]=j;}S[t]=state;V[t]=v;prev=state;}replay+=T*H;}
 vector<int64_t> hist()const{vector<int64_t>h(L.size());for(size_t t=0;t<T;++t)++h[at(X[t].b,V[t])];return h;}
 long double score(const vector<int64_t>&h)const{long double a=0;for(size_t i=0;i<h.size();++i)if(h[i])a+=h[i]*L[i];return a;}
 bool exact_pos(const vector<int64_t>&h,int gg)const{map<uint64_t,int64_t>d;for(size_t i=0;i<h.size();++i)if(h[i])d[num(i/(H+1),i%(H+1),gg)]+=h[i];return ratio_pos(d);}
 Eval trial(int k,int j,Row alt){Eval e;e.h.resize(L.size());U diff=0;size_t t=0;const auto&pos=P[k];size_t pi=0;Row old=R[k*H+j];while(t<T){if(X[t].reset)diff=0;while(pi<pos.size()&&pos[pi]<t)++pi;if(!diff){if(pi==pos.size())break;t=pos[pi];}int c=X[t].ctx;U A=diff;if(diff){U b=diff;while(b){int z=__builtin_ctzll(b);b&=b-1;for(int q=head[t*H+z];q!=255;q=nxt[t*H+q]){A|=U(1)<<q;++e.edge;}}}if(c==k)A|=U(1)<<j;U prev=t&&!X[t].reset?(S[t-1]^diff):0,newdiff=0;int dv=0;while(A){int h=__builtin_ctzll(A);A&=A-1;Row r=(h==j&&c==k)?alt:R[c*H+h];int z=output(r,prev,h),o=bit(S[t],h);if(z!=o)newdiff|=U(1)<<h;dv+=vote(r,z,X[t].y)-vote(R[c*H+h],o,X[t].y);++e.local;}if(dv){int a=at(X[t].b,V[t]),b=at(X[t].b,int(V[t])+dv);--e.h[a];++e.h[b];}diff=newdiff;++t;++e.times;}
 e.gain=score(e.h);cand_calls+=e.local;cand_edges+=e.edge;++candidates;return e;}
 Eval label(int k,int j,int l){Eval e;e.h.resize(L.size());Row r=R[k*H+j],a=r;a.lab=l;for(auto t:P[k]){int st=bit(S[t],j),dv=vote(a,st,X[t].y)-vote(r,st,X[t].y);if(dv){--e.h[at(X[t].b,V[t])];++e.h[at(X[t].b,int(V[t])+dv)];}++e.local;}e.gain=score(e.h);cand_calls+=e.local;++candidates;return e;}
 bool apply_label(int k,int j,int l,const Eval&e){if(e.gain<=0||!exact_pos(e.h,g))return false;Row&r=R[k*H+j];Row a=r;a.lab=l;for(auto t:P[k]){int st=bit(S[t],j);V[t]+=vote(a,st,X[t].y)-vote(r,st,X[t].y);}r=a;++commits;return true;}
 void gate(){auto h=hist();long double best=-INFINITY;int gg=0;for(int d=0;d<256;++d){long double s=0;for(size_t i=0;i<h.size();++i)if(h[i])s+=h[i]*log2l((long double)num(i/(H+1),i%(H+1),d)/(256.L*256.L*(2*H+2)));if(s>best){best=s;gg=d;}}if(gg!=g){map<uint64_t,int64_t>d;for(size_t i=0;i<h.size();++i)if(h[i]){int b=i/(H+1),v=i%(H+1);d[num(b,v,gg)]+=h[i];d[num(b,v,g)]-=h[i];}if(ratio_pos(d))g=gg;}table();}
 long double slope(const vector<int64_t>&h)const{long double v=0;for(size_t i=0;i<h.size();++i)if(h[i])v+=h[i]*(256.L*(1+2*(i%(H+1)))/((2*H+2)*(i/(H+1)))-1);return v;}
 static vector<mpz_class>& reciprocal_scale(){static vector<mpz_class>z=[](){mpz_class L=1;for(int b=1;b<256;++b)mpz_lcm_ui(L.get_mpz_t(),L.get_mpz_t(),b);vector<mpz_class>a(256);for(int b=1;b<256;++b)a[b]=L/b;return a;}();return z;}
 bool slope_pos(const vector<int64_t>&h)const{auto&W=reciprocal_scale();mpz_class v=0;for(size_t i=0;i<h.size();++i)if(h[i])v+=W[i/(H+1)]*(long)(h[i]*(1+2*(i%(H+1))));return v>0;}
 // All state-conditioned readout choices jointly maximize derivative at gate 0.
 // Votes enter derivative linearly; exact weighted counts require no search.
 uint64_t slope_labels(){auto&W=reciprocal_scale();uint64_t changed=0;for(int k=0;k<K;++k)for(int j=0;j<H;++j){array<array<long,256>,2>d{};for(auto t:P[k])d[bit(S[t],j)][X[t].b]+=X[t].y?1:-1;int l=0;for(int st=0;st<2;++st){mpz_class a=0;for(int b=1;b<256;++b)if(d[st][b])a+=W[b]*d[st][b];if(a>0)l|=1<<st;}if(R[k*H+j].lab!=l){R[k*H+j].lab=l;++changed;}}forward();return changed;}
 // A certified upper tangent on ALL relaxed readout labels and all real g
 // at fixed transition graph. P(λ) affine in (g,g*label), feasible convex hull
 // equals OFF and gate-on binary-label vertices; exact integer intervals.
 bool tangent(uint64_t d)const{if(d<2||d>(U(1)<<40))throw runtime_error("denominator ABI");I g=0,off=0,inv=0;uint64_t D=2*H+2,den=d*256*D;vector<I>wt(T);auto h=hist();for(size_t i=0;i<h.size();++i)if(h[i]){uint64_t b=i/(H+1),v=i%(H+1),base=d*D*b,n=(d-1)*D*b+256*(1+2*v);g+=h[i]*(ilog(n).h-ilog(base).l);off+=h[i]*(ceildiv(SCALE*base,n)-SCALE);inv+=h[i]*ceildiv(SCALE*den,n);}for(size_t t=0;t<T;++t){uint64_t n=(d-1)*D*X[t].b+256*(1+2*V[t]);wt[t]=ceildiv(SCALE*den,n);}I best=0;for(int k=0;k<K;++k)for(int j=0;j<H;++j){I q[2][2]={{0,0},{0,0}};for(auto t:P[k])q[bit(S[t],j)][X[t].y]+=wt[t];best+=max(q[0][0],q[0][1])+max(q[1][0],q[1][1]);}I on=ceildiv(inv+2*best,D)-I(T)*SCALE;I upper=g+max(I(0),max(off,on));I cost=I(pack().size()*8)*atanh2(1,3).l;
 auto cv=[](I x){return (long double)x/(long double)SCALE;};cout<<"tangent d "<<d<<" gain_upper_nat "<<cv(g)<<" off_upper "<<cv(off)<<" best_on_upper "<<cv(on)<<" full_relaxed_upper "<<cv(upper)<<" wire_lower_nat "<<cv(cost)<<" CERT "<<(upper<cost)<<endl;return upper<cost;}
 // Same convex hull independently in each observed context. This is a
 // superset of any per-context q8 gate and binary readouts, fixed states.
 void group_tangent(uint64_t d)const{if(d<2||d>(U(1)<<40))throw runtime_error("denominator ABI");array<I,16>g{},off{},inv{},best{},count{};array<int,16>aa{};array<vector<int64_t>,16>G;for(int k=0;k<K;++k)G[k].resize(L.size());for(size_t t=0;t<T;++t)++G[X[t].ctx][at(X[t].b,V[t])];
 // Feasible tangent point: maximize numerical score along each fixed-label
 // q8 gate row; the upper certificate is exact independent of choice.
 long double actual=0;for(int k=0;k<K;++k){long double best=-INFINITY,b0=0;int a0=0;for(int a=0;a<256;++a){long double s=0;for(size_t i=0;i<G[k].size();++i)if(G[k][i])s+=G[k][i]*logl((long double)num(i/(H+1),i%(H+1),a)/num(i/(H+1),i%(H+1),0));if(a==0)b0=s;if(s>best){best=s;a0=a;}}actual+=best;aa[k]=max(1,a0);cout<<"fit gate group "<<k<<" gate "<<a0<<" gain_nat "<<best<<"\n";}
 uint64_t D=2*H+2,den=d*256*D;vector<I>wt(T);for(size_t t=0;t<T;++t){int k=X[t].ctx;uint64_t b=X[t].b,v=V[t],base=d*D*b,n=(d-aa[k])*D*b+uint64_t(aa[k])*256*(1+2*v);g[k]+=ilog(n).h-ilog(base).l;off[k]+=ceildiv(SCALE*base,n)-SCALE;wt[t]=ceildiv(SCALE*den,n);inv[k]+=wt[t];++count[k];}
 for(int k=0;k<K;++k)for(int j=0;j<H;++j){I q[2][2]={{0,0},{0,0}};for(auto t:P[k])q[bit(S[t],j)][X[t].y]+=wt[t];best[k]+=max(q[0][0],q[0][1])+max(q[1][0],q[1][1]);}
 I total=0;auto cv=[](I x){return (long double)x/(long double)SCALE;};for(int k=0;k<K;++k){I on=ceildiv(inv[k]+2*best[k],D)-count[k]*SCALE,upper=g[k]+max(I(0),max(off[k],on));total+=upper;cout<<"group "<<k<<" events "<<(long)count[k]<<" upper_nat "<<cv(upper)<<"\n";}I cost=I(pack().size()*8)*atanh2(1,3).l;cout<<"actual all groups gain_nat "<<actual<<" ALL groups relaxed upper_nat "<<cv(total)<<" wire_lower_nat "<<cv(cost)<<" CERT "<<(total<cost)<<endl;}
 long double base()const{long double x=0;for(auto a:X)x+=log2l(a.b/256.L);return x;}
 vector<uint8_t> pack()const{vector<uint8_t>b={'C','B','K','1',uint8_t(H),uint8_t(g)};int pos=0;auto wr=[&](int x,int n){for(int j=0;j<n;++j){if(pos%8==0)b.push_back(0);b.back()|=((x>>j)&1)<<(pos%8);++pos;}};for(auto r:R){wr(r.op,4);wr(r.a[0],w);wr(r.a[1],w);wr(r.lab,2);}if((int)b.size()>cap)throw runtime_error("wire cap");return b;}
 void unpack(const vector<uint8_t>&b){if(b.size()<6||b[4]!=H)throw runtime_error("wire H");g=b[5];table();int pos=0;auto rd=[&](int n){int a=0;for(int j=0;j<n;++j){a|=((b[6+pos/8]>>(pos%8))&1)<<j;++pos;}return a;};for(auto&r:R){r.op=rd(4);r.a[0]=rd(w);r.a[1]=rd(w);r.lab=rd(2);if(r.a[0]>=H||r.a[1]>=H)throw runtime_error("route");}if(pack()!=b)throw runtime_error("canonical wire");}
 void save(const char*path){auto b=pack();ofstream f(path,ios::binary);f.write((char*)b.data(),b.size());}
};
vector<Event>load(const char*p){ifstream f(p,ios::binary|ios::ate);auto n=f.tellg();if(n<0||n%4)throw runtime_error("file");vector<Event>x(n/4);f.seekg(0);f.read((char*)x.data(),n);return x;}
vector<uint8_t>readcp(const char*p){ifstream f(p,ios::binary|ios::ate);auto n=f.tellg();vector<uint8_t>b(n);f.seekg(0);f.read((char*)b.data(),n);return b;}
int main(int argc,char**argv){if(argc<5)return 2;int cap=atoi(argv[3]);auto t0=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};Model M(load(argv[2]),cap);if(string(argv[1])=="group"){M.unpack(readcp(argv[4]));M.forward();M.group_tangent(256);return 0;}if(string(argv[1])=="tangent"){M.unpack(readcp(argv[4]));M.forward();for(int k=8;k<=40;++k){if(M.tangent(U(1)<<k))break;}return 0;}if(string(argv[1])=="eval"){M.unpack(readcp(argv[4]));M.forward();cout<<"eval H "<<M.H<<" gate "<<M.g<<" slope "<<M.slope(M.hist())<<" bits "<<-M.score(M.hist())<<" base "<<-M.base()<<" rawbytes "<<M.T/8<<" wire "<<M.pack().size()<<" sec "<<sec()<<endl;return 0;}double budget=atof(argv[5]);if(string(argv[1])=="activate"){M.unpack(readcp(argv[4]));M.forward();auto b=M.base();cout<<"activation before slope "<<M.slope(M.hist())<<" sec "<<sec()<<endl;auto n=M.slope_labels();M.gate();cout<<"slope optimal labels "<<n<<" slope "<<M.slope(M.hist())<<" gate "<<M.g<<" gain "<<M.score(M.hist())-b<<" sec "<<sec()<<endl;vector<int>keys(16);iota(keys.begin(),keys.end(),0);sort(keys.begin(),keys.end(),[&](int a,int b){return M.P[a].size()>M.P[b].size();});bool progress=true;while(!M.g&&progress&&sec()<budget){progress=false;for(int k:keys){for(int j=0;j<M.H&&sec()<budget;++j){Row r=M.R[k*M.H+j],best=r;Eval E;long double v=0;auto consider=[&](Row a){if(sec()>=budget)return;auto q=M.trial(k,j,a);auto z=M.slope(q.h);if(z>v){v=z;best=a;E=move(q);}};for(int o=0;o<16&&sec()<budget;++o)if(o!=r.op){Row a=r;a.op=o;consider(a);}for(int u=0;u<2;++u)for(int h=0;h<M.H&&sec()<budget;++h)if(h!=r.a[u]){Row a=r;a.a[u]=h;consider(a);}if(!E.h.empty()&&M.slope_pos(E.h)){M.R[k*M.H+j]=best;M.forward();auto c=M.slope_labels();M.gate();++M.commits;progress=true;cout<<"aux slope accept k "<<k<<" cell "<<j<<" dslope "<<v<<" global slope "<<M.slope(M.hist())<<" gate "<<M.g<<" gain "<<M.score(M.hist())-b<<" labels "<<c<<" sec "<<sec()<<endl;M.save(argv[4]);}if(M.g)break;}if(M.g||sec()>=budget)break;}}M.save(argv[4]);cout<<"ACTIVATION FINAL H "<<M.H<<" gate "<<M.g<<" slope "<<M.slope(M.hist())<<" bits "<<-M.score(M.hist())<<" base "<<-b<<" gain "<<M.score(M.hist())-b<<" rawbytes "<<M.T/8<<" wire "<<M.pack().size()<<" sec "<<sec()<<" candidate_local "<<M.cand_calls<<" reverse_edges "<<M.cand_edges<<" candidates "<<M.candidates<<" commits "<<M.commits<<" replay_local "<<M.replay<<endl;return 0;}M.forward();long double base=M.base();cout<<"init H "<<M.H<<" T "<<M.T<<" wire "<<M.pack().size()<<" prep "<<sec()<<endl;
 // Validate one state/address/label joint edit against full replay on actual FIT.
 {int k=0,j=0;Row r=M.R[k*M.H+j],a=r;a.op^=15;a.a[0]=(r.a[0]+1)%M.H;a.lab^=3;auto e=M.trial(k,j,a);auto old=M.hist();M.R[k*M.H+j]=a;M.forward();auto nw=M.hist();for(size_t i=0;i<nw.size();++i)if(nw[i]-old[i]!=e.h[i])throw runtime_error("delta mismatch");M.R[k*M.H+j]=r;M.forward();cout<<"exact actual joint delta histogram PASS "<<sec()<<endl;}
 vector<int>keys(16);iota(keys.begin(),keys.end(),0);sort(keys.begin(),keys.end(),[&](int a,int b){return M.P[a].size()>M.P[b].size();});
 // Initialization learns all readouts from raw bits at maximum representable expert gate.
 for(int k:keys){for(int j=0;j<M.H&&sec()<budget;++j){int best=M.R[k*M.H+j].lab;Eval E;for(int l=0;l<4;++l)if(l!=M.R[k*M.H+j].lab){auto q=M.label(k,j,l);if(q.gain>E.gain){E=move(q);best=l;}}if(!E.h.empty())M.apply_label(k,j,best,E);}if(sec()>=budget)break;}
 M.gate();cout<<"after init gate "<<M.g<<" gain "<<M.score(M.hist())-base<<" sec "<<sec()<<" commits "<<M.commits<<endl;
 // Select positive current joint edits, not a forced architecture-specific target.
 // When the best mixture is off, no positive tied edit at g=0 is meaningful.
 bool progress=true;while(M.g&&progress&&sec()<budget){progress=false;for(int k:keys){for(int j=0;j<M.H&&sec()<budget;++j){Row r=M.R[k*M.H+j],best=r;Eval E;auto consider=[&](Row a){if(sec()>=budget)return;auto q=M.trial(k,j,a);if(q.gain>E.gain){E=move(q);best=a;}};for(int o=0;o<16&&sec()<budget;++o)if(o!=r.op){Row a=r;a.op=o;consider(a);}for(int s=0;s<2;++s)for(int h=0;h<M.H&&sec()<budget;++h)if(h!=r.a[s]){Row a=r;a.a[s]=h;consider(a);}if(!E.h.empty()&&E.gain>0&&M.exact_pos(E.h,M.g)){M.R[k*M.H+j]=best;M.forward();++M.commits;progress=true;cout<<"accept k "<<k<<" cell "<<j<<" gain "<<E.gain<<" sec "<<sec()<<endl;M.gate();M.save(argv[4]);}if(!M.g)break;}if(sec()>=budget||!M.g)break;}}
 M.save(argv[4]);cout<<"FINAL H "<<M.H<<" gate "<<M.g<<" slope "<<M.slope(M.hist())<<" bits "<<-M.score(M.hist())<<" base "<<-base<<" gain "<<M.score(M.hist())-base<<" rawbytes "<<M.T/8<<" wire "<<M.pack().size()<<" sec "<<sec()<<" candidate_local "<<M.cand_calls<<" reverse_edges "<<M.cand_edges<<" candidates "<<M.candidates<<" commits "<<M.commits<<" replay_local "<<M.replay<<endl;
}
