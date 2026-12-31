// Full nested per-head suffix override dynamic program + fixed-charge dual bound.
// Uses portable CGM1 wire and observed compressed context geometry.
#define main antichain_main
#include "global_context_incumbent.cpp"
#undef main
#include <limits>
using I=__int128_t;using U=uint64_t;constexpr I SCALE=I(1)<<60;constexpr int64_t S=1LL<<32;
struct IV{I l,h;};static I cd(I a,I b){return (a+b-1)/b;}
static IV atanh2(U a,U b){IV z{SCALE*a/b,cd(SCALE*a,b)};IV z2{z.l*z.l/SCALE,cd(z.h*z.h,SCALE)},p=z;I lo=0,hi=0;for(int k=0;k<21;++k){lo+=2*p.l/(2*k+1);hi+=cd(2*p.h,2*k+1);p={p.l*z2.l/SCALE,cd(p.h*z2.h,SCALE)};}return{lo,hi+1};}
static IV lni(U n){int e=63-__builtin_clzll(n);U a=U(1)<<e;IV l=atanh2(1,3),z=atanh2(n-a,n+a);return{z.l+e*l.l,z.h+e*l.h};}
static array<int64_t,256> low,high;
void logtable(){IV a=lni(256),l=lni(2);for(int q=1;q<256;++q){auto z=lni(q);low[q]=(a.l-z.h)*S/l.h;high[q]=cd((a.h-z.l)*S,l.l);}}
struct D{array<U,4> flag{};uint8_t q=128;};using Vec=array<int64_t,256>;
struct FullDP{
 Search&t;vector<D> d;int head=0,lambda=8;uint64_t cells=0;Model out;int64_t objective=0;
 FullDP(Search&s):t(s),d(s.node.size()){out.root.fill(128);}
 Count get(int v){auto&x=t.node[v].exposed;auto j=lower_bound(x.begin(),x.end(),head,[](Count x,int p){return x.p<p;});return j!=x.end()&&j->p==head?*j:Count{head,0,0};}
 int64_t fee(int v){auto&n=t.node[v];int open=n.key.size()+((2*n.key.size()+1)<128?1:2);return int64_t(lambda)*(2*S+(int64_t(open)*S)/n.exposed.size());}
 Vec rec(int v){auto&n=t.node[v];auto a=get(v);Vec f{};if(!a.a&&!a.b)return f;cells++;for(int c:n.child){auto z=get(c);if(!z.a&&!z.b)continue;auto g=rec(c);for(int q=1;q<256;++q)f[q]+=g[q];a.a-=z.a;a.b-=z.b;}
 for(int q=1;q<256;++q)f[q]+=int64_t(a.a)*low[256-q]+int64_t(a.b)*low[q];int b=1;for(int q=2;q<256;++q)if(f[q]<f[b])b=q;D z;z.q=b;if(v){int64_t p=f[b]+fee(v);for(int q=1;q<256;++q)if(f[q]>p){z.flag[q>>6]|=U(1)<<(q&63);f[q]=p;}}d[v]=z;return f;}
 void walk(int v,int q){if(v&&((d[v].flag[q>>6]>>(q&63))&1)){q=d[v].q;out.group[t.node[v].key].emplace_back(head,q);}for(int c:t.node[v].child){auto x=get(c);if(x.a||x.b)walk(c,q);}}
 pair<Model,int64_t> solve(int price){lambda=price;out.group.clear();out.root.fill(128);objective=0;cells=0;for(head=0;head<255;++head){auto n=get(0);if(!n.a&&!n.b)continue;auto f=rec(0);int q=d[0].q;out.root[head]=q;objective+=f[q];walk(0,q);}objective+=int64_t(lambda)*263*S;return{out,objective};}
};
int main(int ac,char**av){if(ac<6)return 2;cout.precision(17);auto t0=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-t0).count();};logtable();for(int q=1;q<256;++q){L0[q]=-log2((256-q)/256.);L1[q]=-log2(q/256.);}vector<uint8_t>raw=readall(av[1]),pos=readall(av[2]);int cap=stoi(av[3]);double budget=stod(av[4]);if(raw.size()>U(numeric_limits<int64_t>::max())/(U(S)*64))throw runtime_error("precision ledger cap");Model init;init.root.fill(128);vector<U>weights(raw.size(),1);Search s(raw,init,pos,weights);FullDP D(s);cout<<"{\"kind\":\"PREP\",\"nodes\":"<<s.node.size()<<",\"count_cells\":"<<s.count_cells<<",\"sec\":"<<sec()<<"}"<<endl;
 double best=INFINITY;int64_t maxlb=numeric_limits<int64_t>::min();int lo=0,hi=0;set<int>done;int p=8;int bestwire=0;double bestbits=0;
 while(sec()<budget){done.insert(p);auto [m,dual]=D.solve(p);auto b=pack(m);auto score0=score(m,raw,pos);int64_t losslo=0,losshi=0;for(int j=1;j<256;j++){losslo+=score0.count[j]*low[j];losshi+=score0.count[j]*high[j];}int64_t lb=dual-int64_t(p)*cap*S;maxlb=max(lb,maxlb);bool feasible=b.size()<=size_t(cap);if(feasible){hi=hi?min(hi,p):p;if(score0.bits<best){best=score0.bits;bestwire=b.size();bestbits=score0.bits;writeall(av[5],b);}}else lo=max(lo,p);
 cout<<"{\"kind\":\"SOLVE\",\"price_bits_per_byte\":"<<p<<",\"wire\":"<<b.size()<<",\"raw_bits\":"<<score0.bits<<",\"raw_upper_bits\":"<<double(losshi)/S<<",\"dual_priced_lower_bits\":"<<double(dual)/S<<",\"hardcap_nll_lower_bits\":"<<double(lb)/S<<",\"cells\":"<<D.cells<<",\"feasible\":"<<(feasible?"true":"false")<<",\"sec\":"<<sec()<<"}"<<endl;
 if(!hi){if(p>=int(64*raw.size()))break;p*=2;}else if(hi>lo+1){p=lo+(hi-lo)/2;if(p<8)p=8;if(done.count(p))break;}else break;
 }
 cout<<"{\"kind\":\"FINAL\",\"bestwire\":"<<bestwire<<",\"bestbits\":"<<bestbits<<",\"certified_nll_lower_bits\":"<<double(maxlb)/S<<",\"sec\":"<<sec()<<"}"<<endl;
}
