// Exact dyadic causal state attention. All integer probabilities; approximate
// log scores only propose edits; GMP products certify actual accepted changes.
#include <bits/stdc++.h>
#include <gmpxx.h>
using namespace std;
using U=uint64_t;using V=__uint128_t;
struct Event{uint16_t q;uint8_t y;U b;};
struct Model{int d=0,g=0,mode=0,e=0;vector<U> c;};
struct State{vector<U>Z,A;};
vector<Event>x;int K,T;static constexpr U MAX=~U(0);
double sec(){static auto st=chrono::steady_clock::now();return chrono::duration<double>(chrono::steady_clock::now()-st).count();}
void readEvents(string n){ifstream f(n,ios::binary);uint32_t k,t;f.read((char*)&k,4);f.read((char*)&t,4);K=k;T=t;x.resize(T);for(auto &p:x){f.read((char*)&p.q,2);f.read((char*)&p.y,1);f.read((char*)&p.b,8);assert(p.q<K&&p.b);}assert(f&&K&&T);}
U weight(const Model&m,int q,int k){if(m.mode==0)return 1;if(m.mode==1)return q==k?1ULL<<m.e:1;return 1ULL<<(2*(m.d-__builtin_popcountll(m.c[q]^m.c[k])));}
vector<U> weights(const Model&m){vector<U>w((size_t)K*K);for(int q=0;q<K;q++)for(int k=0;k<K;k++)w[(size_t)q*K+k]=weight(m,q,k);return w;}
// Direct query or running all-query accumulation are semantically equivalent.
// Choose by observed K, T and available storage; direct query keeps O(K*256).
State stats(const Model&m){vector<U>N(K),C(K*256),Y(256);State s{vector<U>(T),vector<U>(T)};auto w=m.mode==2?weights(m):vector<U>();for(int t=0;t<T;t++){auto[q,y,b]=x[t];U z=0,a=0;if(m.mode!=2){U u=m.mode==1?((1ULL<<m.e)-1):0;z=t+u*N[q];a=Y[y]+u*C[y*K+q];}else{size_t p=(size_t)q*K;for(int k=0;k<K;k++){U u=w[p+k];z+=u*N[k];a+=u*C[y*K+k];}}s.Z[t]=z;s.A[t]=a;N[q]++;C[y*K+q]++;Y[y]++;}return s;}
struct Rat{V n,d;};
Rat rat(const Event&p,U z,U a,int g){
 if(!z||!g)return{p.b,(V)1<<64};
 return{(V)(256-g)*p.b*z+((V)g*a<<64),((V)z)<<72};
}
double loss(const Event&p,U z,U a,int g){if(!z||!g)return 64.-log2((double)p.b);
 // exact rational converted only for ranking, not acceptance.
 Rat r=rat(p,z,a,g);return log2((double)r.d)-log2((double)r.n);}
double score(const State&s,int g){double v=0;for(int t=0;t<T;t++)v+=loss(x[t],s.Z[t],s.A[t],g);return v;}
mpz_class wide(V n){U p[2]={(U)n,(U)(n>>64)};mpz_class a;mpz_import(a.get_mpz_t(),2,-1,8,0,0,p);return a;}
struct Prod{vector<mpz_class> a;vector<bool>has;void mul(V n){assert(n);mpz_class p=wide(n);size_t i=0;while(i<has.size()&&has[i]){p*=a[i];has[i]=false;i++;}if(i==has.size()){has.push_back(true);a.push_back(move(p));}else{has[i]=true;a[i]=move(p);}}mpz_class get(){mpz_class z=1;for(size_t i=0;i<a.size();i++)if(has[i])z*=a[i];return z;}};
int ctz(V z){U lo=(U)z;return lo?__builtin_ctzll(lo):64+__builtin_ctzll((U)(z>>64));}
int exactCompare(const State&a,int ga,int wa,const State&b,int gb,int wb){ // P_b/price_b vs P_a/price_a
 Prod p,q;long long exp=8LL*(wa-wb);
 auto add=[&](V v,bool top){int k=ctz(v);exp+=top?k:-k;v>>=k;if(v>1)(top?p:q).mul(v);};
 for(int t=0;t<T;t++){Rat u=rat(x[t],a.Z[t],a.A[t],ga),v=rat(x[t],b.Z[t],b.A[t],gb);if(u.n==v.n&&u.d==v.d)continue;add(v.n,true);add(u.d,true);add(u.n,false);add(v.d,false);}
 mpz_class P=p.get(),Q=q.get();if(exp>=0)P<<=exp;else Q<<=-exp;return mpz_cmp(P.get_mpz_t(),Q.get_mpz_t());
}
int bestgate(const State&s){int lo=0,hi=255;while(lo<hi){int m=(lo+hi)/2;if(score(s,m+1)<score(s,m))lo=m+1;else hi=m;}return lo;}
int wire(const Model&m){return 4+1+1+1+(m.mode==2?(K*m.d+7)/8:0);}
void writeModel(const Model&m,string name){ofstream f(name,ios::binary);f.write("IAT1",4);f.put(m.mode);f.put(m.g);f.put(m.mode==2?m.d:m.e);if(m.mode==2){vector<uint8_t>b((K*m.d+7)/8);for(int i=0;i<K;i++)for(int j=0;j<m.d;j++)if((m.c[i]>>j)&1)b[(i*m.d+j)/8]|=1<<((i*m.d+j)%8);f.write((char*)b.data(),b.size());}}
vector<double> flipScores(const Model&m,const State&s,const vector<U>&w,int a){
 // All bits of state a, exact change in every use as query/key.
 vector<double>L(m.d,0.);vector<U>N(K),C(K*256);
 for(int t=0;t<T;t++){auto[q,y,b]=x[t];U z=s.Z[t],v=s.A[t];double old=loss(x[t],z,v,m.g);
  if(q==a){
   vector<U>sm(m.d),sa(m.d);U tot=0,ta=0;
   for(int k=0;k<K;k++)if(k!=a&&N[k]){U wk=w[(size_t)a*K+k];U nz=wk*N[k],na=wk*C[k*256+y];tot+=nz;ta+=na;U mask=(~(m.c[a]^m.c[k]))&((1ULL<<m.d)-1);while(mask){int p=__builtin_ctzll(mask);mask&=mask-1;sm[p]+=nz;sa[p]+=na;}}
   for(int p=0;p<m.d;p++){assert(sm[p]%4==0&&sa[p]%4==0);U zz=z-3*(sm[p]/4)+3*(tot-sm[p]),aa=v-3*(sa[p]/4)+3*(ta-sa[p]);L[p]+=loss(x[t],zz,aa,m.g)-old;}
  }else if(N[a]){
   U wk=w[(size_t)q*K+a],n=wk*N[a],c=wk*C[a*256+y],dif=m.c[q]^m.c[a];
   double pl=dif?loss(x[t],z+3*n,v+3*c,m.g)-old:0.;
   double mi=0;if(dif!=((1ULL<<m.d)-1)){assert(n%4==0&&c%4==0);mi=loss(x[t],z-3*(n/4),v-3*(c/4),m.g)-old;}
   for(int p=0;p<m.d;p++)L[p]+=(dif>>p&1)?pl:mi;
  }
  N[q]++;C[q*256+y]++;
 }
 return L;
}
U splitmix(U x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
Model readModel(string name){ifstream f(name,ios::binary);char a[4];f.read(a,4);assert(string(a,4)=="IAT1");Model m;m.mode=f.get();m.g=f.get();int p=f.get();assert(p>=0&&m.g>=0&&m.mode>=0&&m.mode<=2);if(m.mode==2){m.d=p;vector<uint8_t>b((K*m.d+7)/8);f.read((char*)b.data(),b.size());m.c.assign(K,0);for(int i=0;i<K;i++)for(int j=0;j<m.d;j++)if(b[(i*m.d+j)/8]>>((i*m.d+j)%8)&1)m.c[i]|=1ULL<<j;}else m.e=p;assert(f&&f.peek()==EOF);return m;}
int main(int argc,char**argv){readEvents(argv[1]);if(string(argv[2])=="eval"){cout<<setprecision(15);Model b;auto B=stats(b);cout<<"BASE "<<score(B,0)<<" events "<<T<<endl;for(int j=3;j<argc;j++){auto m=readModel(argv[j]);auto s=stats(m);cout<<argv[j]<<" loss "<<score(s,m.g)<<" wire "<<wire(m)+8<<" gate "<<m.g<<" exact_vs_base "<<exactCompare(B,0,0,s,m.g,wire(m)+8)<<endl;}return 0;}int cap=stoi(argv[2]);double budget=stod(argv[3]);U seed=stoull(argv[4]);string out=argv[5];cout<<setprecision(15);
 int D=min((cap-7)*8/K,(127-64-8-(int)ceil(log2(T+1.)))/2);assert(D>0&&D<=31);
 Model base;auto u=stats(base);double raw=score(u,0);cout<<"BASE "<<raw<<" K "<<K<<" D "<<D<<endl;
 Model id;id.mode=1;double ib=raw;State is=u;
 // Compare every feasible integer identity exponent. Exact proof of best gate
 // by concavity isn't claimed for floating proposal; final choice exact vs base.
 for(int e=0;e<=2*D;e++){Model z;z.mode=1;z.e=e;auto s=stats(z);z.g=bestgate(s);double n=score(s,z.g);if(n<ib){id=z;ib=n;is=move(s);}}
 int iv=exactCompare(u,0,0,is,id.g,wire(id)+8);cout<<"IDENTITY "<<ib<<" gate "<<id.g<<" exp "<<id.e<<" wire "<<wire(id)<<" exact_vs_base "<<iv<<" wall "<<sec()<<endl;writeModel(id,out+"_identity.bin");
 Model m;m.mode=2;m.d=D;m.c.resize(K);for(int i=0;i<K;i++)m.c[i]=splitmix(seed+i)&((1ULL<<D)-1);auto s=stats(m);m.g=bestgate(s);double n=score(s,m.g);cout<<"INITIAL "<<n<<" gate "<<m.g<<" wire "<<wire(m)<<" wall "<<sec()<<endl;
 vector<int> order(K),freq(K);iota(order.begin(),order.end(),0);for(auto&v:x)freq[v.q]++;stable_sort(order.begin(),order.end(),[&](int a,int b){return freq[a]>freq[b];});int tried=0,accepted=0;double fitstart=sec();
 for(int a:order){if(sec()-fitstart>=budget||!freq[a])break;auto w=weights(m);auto l=flipScores(m,s,w,a);int p=min_element(l.begin(),l.end())-l.begin();tried++;if(l[p]>=0)continue;Model next=m;next.c[a]^=1ULL<<p;auto ns=stats(next);next.g=bestgate(ns);double nn=score(ns,next.g);int c=exactCompare(s,m.g,wire(m),ns,next.g,wire(next));if(c>0){m=move(next);s=move(ns);n=nn;accepted++;cout<<"EDIT "<<a<<" bit "<<p<<" loss "<<n<<" gate "<<m.g<<" verified "<<c<<" tried "<<tried<<" wall "<<sec()<<endl;writeModel(m,out+"_learned.bin");}}
 writeModel(m,out+"_learned.bin");int cmp=exactCompare(is,id.g,wire(id),s,m.g,wire(m));cout<<"RESULT "<<n<<" identity "<<ib<<" base "<<raw<<" tried "<<tried<<" accepted "<<accepted<<" wire "<<wire(m)<<" exact_vs_identity "<<cmp<<" wall "<<sec()<<endl;
}
