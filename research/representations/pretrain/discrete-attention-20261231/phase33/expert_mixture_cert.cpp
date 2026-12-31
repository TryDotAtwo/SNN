#define main integer_training_main
#include "integer_attention_train.cpp"
#undef main
struct BigProd2{vector<mpz_class>a;vector<bool>has;void mul(mpz_class p){if(p==1)return;size_t i=0;while(i<has.size()&&has[i]){p*=a[i];has[i]=false;i++;}if(i==has.size()){has.push_back(true);a.push_back(move(p));}else{has[i]=true;a[i]=move(p);}}mpz_class get(){mpz_class z=1;for(size_t i=0;i<a.size();i++)if(has[i])z*=a[i];return z;}};
struct R{mpz_class n=1,d=1;};
struct E{int a,b,k;bool global;vector<int>state_a;};
struct M{vector<E>e;};
uint16_t u16(istream&f){uint16_t a;f.read((char*)&a,2);assert(f);return a;}
int i16(istream&f){return (int16_t)u16(f);}
M parse(string p){ifstream f(p,ios::binary);char t[4];f.read(t,4);M m;if(string(t,4)=="BAS1"){int a=i16(f);int n=u16(f);E z{a,0,256,false,vector<int>(K,a)};for(int i=0;i<n;i++){int q=u16(f);assert(q<K);z.state_a[q]=i16(f);}m.e.push_back(move(z));}
else{assert(string(t,4)=="AEX1");int n=u16(f),tot=0;for(int i=0;i<n;i++){int a=i16(f),g=f.get(),b=0;assert(g==0||g==1);if(g)b=i16(f);int k=u16(f);assert(k>0);tot+=k;m.e.push_back({a,b,k,bool(g),{}});}assert(tot==256);}assert(f.peek()==EOF);return m;}
struct Acc{BigProd2 n,d;};
vector<R> evidence(const M&m){int J=m.e.size();vector<Acc>A((size_t)K*J);vector<U>N(K),C((size_t)K*256),Y(256);U t=0;
for(auto v:x){int q=v.q,y=v.y;for(int j=0;j<J;j++){auto &e=m.e[j];int a=e.state_a.empty()?e.a:e.state_a[q],b=e.b,s=max(0,-a);if(e.global)s=max(s,-b);mpz_class al=mpz_class(1)<<(a+s),D=al+(mpz_class(N[q])<<s),C0=mpz_class(C[(size_t)q*256+y])<<s;if(e.global){D+=mpz_class(t)<<(b+s);C0+=mpz_class(Y[y])<<(b+s);}mpz_class n0=al*mpz_class(v.b)+(C0<<64),d0=D<<64;assert(n0>0&&n0<=d0);mpz_class g;mpz_gcd(g.get_mpz_t(),n0.get_mpz_t(),d0.get_mpz_t());n0/=g;d0/=g;auto &z=A[(size_t)q*J+j];z.n.mul(move(n0));z.d.mul(move(d0));}N[q]++;C[(size_t)q*256+y]++;Y[y]++;t++;}
vector<R>out(K);for(int q=0;q<K;q++){vector<R>P(J);for(int j=0;j<J;j++){auto &a=A[(size_t)q*J+j];P[j]={a.n.get(),a.d.get()};}
if(J==1){out[q]=move(P[0]);continue;}
R z;z.n=0;z.d=1;for(int j=0;j<J;j++){z.n=z.n*P[j].d+z.d*P[j].n*m.e[j].k;z.d*=P[j].d;}
z.d*=256;out[q]=move(z);}
return out;}
double l2(const mpz_class&x){long e;double f=mpz_get_d_2exp(&e,x.get_mpz_t());return log2(f)+e;}
int main(int argc,char**argv){sec();readEvents(argv[1]);auto a=evidence(parse(argv[2])),b=evidence(parse(argv[3]));BigProd2 P,Q;long long power=8LL*((long long)filesystem::file_size(argv[2])-(long long)filesystem::file_size(argv[3]));auto add=[&](mpz_class z,bool top){auto n=mpz_scan1(z.get_mpz_t(),0);power+=top?(long long)n:-(long long)n;z>>=n;(top?P:Q).mul(move(z));};long double la=0,lb=0;
for(int q=0;q<K;q++){la+=l2(a[q].d)-l2(a[q].n);lb+=l2(b[q].d)-l2(b[q].n);if(a[q].n*b[q].d!=a[q].d*b[q].n){add(a[q].d,true);add(b[q].n,true);add(a[q].n,false);add(b[q].d,false);}}
auto p=P.get(),z=Q.get();if(power>=0)p<<=power;else z<<=-power;int c=mpz_cmp(p.get_mpz_t(),z.get_mpz_t());cout<<setprecision(16)<<"{\"old_bits\":"<<(double)la<<",\"new_bits\":"<<(double)lb<<",\"old_wire\":"<<filesystem::file_size(argv[2])<<",\"new_wire\":"<<filesystem::file_size(argv[3])<<",\"exact_cmp_new_vs_old\":"<<c<<",\"seconds\":"<<sec()<<"}\n";}
