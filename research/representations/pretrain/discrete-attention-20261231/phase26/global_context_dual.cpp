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
 Search&t;vector<D> d;int head=0,lambda=8;uint64_t cells=0;Model out;vector<array<U,4>> target;vector<uint16_t> tcount;U alpha=0,den=U(1)<<32;int64_t objective=0;
 FullDP(Search&s):t(s),d(s.node.size()),target(s.node.size()),tcount(s.node.size()){out.root.fill(128);}
 Count get(int v){auto&x=t.node[v].exposed;auto j=lower_bound(x.begin(),x.end(),head,[](Count x,int p){return x.p<p;});return j!=x.end()&&j->p==head?*j:Count{head,0,0};}
 int64_t fee(int v){auto&n=t.node[v];int open=n.key.size()+((2*n.key.size()+1)<128?1:2);I m=n.exposed.size(),x=I(open)*S;I share=tcount[v]?(x*(den-alpha)/(I(den)*m)+(((target[v][head>>6]>>(head&63))&1)?x*alpha/(I(den)*tcount[v]):0)):x/m;return int64_t(I(lambda)*(2*S+share));}
 void settarget(const Model&m){for(size_t v=1;v<t.node.size();++v){auto it=m.group.find(t.node[v].key);if(it==m.group.end())continue;tcount[v]=it->second.size();for(auto [p,q]:it->second)target[v][p>>6]|=U(1)<<(p&63);}}
 double derivative(const Model&m){long double z=0;for(size_t v=1;v<t.node.size();++v)if(tcount[v]){auto it=m.group.find(t.node[v].key);if(it==m.group.end())continue;auto&n=t.node[v];int open=n.key.size()+((2*n.key.size()+1)<128?1:2);for(auto [p,q]:it->second){z-=static_cast<long double>(open)/n.exposed.size();if((target[v][p>>6]>>(p&63))&1)z+=static_cast<long double>(open)/tcount[v];}}return double(z*lambda);}

 Vec rec(int v){auto&n=t.node[v];auto a=get(v);Vec f{};if(!a.a&&!a.b)return f;cells++;for(int c:n.child){auto z=get(c);if(!z.a&&!z.b)continue;auto g=rec(c);for(int q=1;q<256;++q)f[q]+=g[q];a.a-=z.a;a.b-=z.b;}
 for(int q=1;q<256;++q)f[q]+=int64_t(a.a)*low[256-q]+int64_t(a.b)*low[q];int b=1;for(int q=2;q<256;++q)if(f[q]<f[b])b=q;D z;z.q=b;if(v){int64_t p=f[b]+fee(v);for(int q=1;q<256;++q)if(f[q]>p){z.flag[q>>6]|=U(1)<<(q&63);f[q]=p;}}d[v]=z;return f;}
 void walk(int v,int q){if(v&&((d[v].flag[q>>6]>>(q&63))&1)){q=d[v].q;out.group[t.node[v].key].emplace_back(head,q);}for(int c:t.node[v].child){auto x=get(c);if(x.a||x.b)walk(c,q);}}
 pair<Model,int64_t> solve(int price){lambda=price;out.group.clear();out.root.fill(128);objective=0;cells=0;for(head=0;head<255;++head){auto n=get(0);if(!n.a&&!n.b)continue;auto f=rec(0);int q=d[0].q;out.root[head]=q;objective+=f[q];walk(0,q);}objective+=int64_t(lambda)*263*S;return{out,objective};}
};
int main(int ac,char**av){if(ac<5)return 2;cout.precision(17);auto t0=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-t0).count();};logtable();for(int q=1;q<256;++q){L0[q]=-log2((256-q)/256.);L1[q]=-log2(q/256.);}auto raw=readall(av[1]),pos=readall(av[2]);int cap=stoi(av[3]);double budget=stod(av[4]);int price=16;Model init;init.root.fill(128);vector<U>weights(raw.size(),1);Search s(raw,init,pos,weights);FullDP D(s);auto [m,orig]=D.solve(price);D.settarget(m);int64_t best=orig;U besta=0,lo=0,hi=D.den;cout<<"INITIAL lower_bits "<<double(orig-int64_t(price)*cap*S)/S<<" derivative "<<D.derivative(m)<<" sec "<<sec()<<endl;U x=hi;
 while(sec()<budget){D.alpha=x;auto [m,v]=D.solve(price);double der=D.derivative(m);if(v>best){best=v;besta=x;}auto cp=pack(m);cout<<"alpha "<<double(x)/D.den<<" lower_bits "<<double(v-int64_t(price)*cap*S)/S<<" derivative "<<der<<" primal_wire "<<cp.size()<<" sec "<<sec()<<endl;if(der>0)lo=x;else hi=x;if(hi<=lo+1)break;U y=lo+(hi-lo)/2;if(y==x)break;x=y;}
 cout<<"FINAL BEST alpha "<<double(besta)/D.den<<" hardcap_lower_bits "<<double(best-int64_t(price)*cap*S)/S<<" improvement "<<double(best-orig)/S<<" sec "<<sec()<<endl;
}
