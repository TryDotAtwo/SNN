// Exact positive dyadic additive query/key memory, arbitrary integer certificate.
#define main integer_training_main
#include "integer_attention_train.cpp"
#undef main
struct AFeat{int e;vector<uint8_t>u,v;};
struct AM{vector<int>e;vector<AFeat>f;};
uint16_t get16(istream&f){uint16_t a;f.read((char*)&a,2);assert(f);return a;}
int16_t geti16(istream&f){return (int16_t)get16(f);}
vector<uint8_t> setread(istream&f){int m=f.get();vector<uint8_t>s(K);if(m==2){fill(s.begin(),s.end(),1);}else if(m==0||m==3){if(m==3)fill(s.begin(),s.end(),1);int n=get16(f);for(int i=0;i<n;i++){int q=get16(f);assert(q<K&&s[q]==(m==3));s[q]=(m==0);}}else{assert(m==1);for(int i=0;i<K;i++){static int b=0;if(i%8==0)b=f.get();s[i]=(b>>(i%8))&1;}}assert(f);return s;}
AM bayread(istream&f){char t[4];f.read(t,4);assert(string(t,4)=="BAS1");int e=geti16(f);int n=get16(f);AM m{vector<int>(K,e),{}};set<int>S;for(int i=0;i<n;i++){int q=get16(f),a=geti16(f);assert(q<K&&S.insert(q).second);m.e[q]=a;}return m;}
AM readAM(string p){ifstream f(p,ios::binary);char t[4];f.read(t,4);f.seekg(0);if(string(t,4)=="BAS1"){auto m=bayread(f);assert(f.peek()==EOF);return m;}assert(string(t,4)=="AQM1");f.seekg(4);int n=get16(f);streampos st=f.tellg();AM m=bayread(f);assert(f.tellg()-st==n);int k=get16(f);for(int i=0;i<k;i++){int e=geti16(f);auto v=setread(f),u=setread(f);m.f.push_back({e,move(u),move(v)});}assert(f.peek()==EOF);return m;}
struct BigRat{mpz_class n,d;};
struct AState{
 AM m;vector<U>N,C,Nf,Cf;
 AState(AM a):m(move(a)),N(K),C((size_t)K*256),Nf(m.f.size()),Cf(m.f.size()*256){}
 BigRat prob(Event v){
  int q=v.q,y=v.y,e=m.e[q],s=max(0,-e);for(auto &f:m.f)if(f.u[q])s=max(s,-f.e);
  mpz_class alpha=mpz_class(1)<<(e+s),Z=alpha+(mpz_class(N[q])<<s),A=mpz_class(C[(size_t)q*256+y])<<s;
  for(size_t j=0;j<m.f.size();j++)if(m.f[j].u[q]){int p=m.f[j].e+s;Z+=mpz_class(Nf[j])<<p;A+=mpz_class(Cf[j*256+y])<<p;}
  mpz_class num=alpha*mpz_class(v.b)+(A<<64),den=Z<<64;assert(num>0&&num<=den);return{move(num),move(den)};
 }
 void observe(Event p){N[p.q]++;C[(size_t)p.q*256+p.y]++;for(size_t j=0;j<m.f.size();j++)if(m.f[j].v[p.q]){Nf[j]++;Cf[j*256+p.y]++;}}
};
struct BigProd{vector<mpz_class>a;vector<bool>has;void mul(mpz_class p){if(p==1)return;size_t i=0;while(i<has.size()&&has[i]){p*=a[i];has[i]=false;i++;}if(i==has.size()){has.push_back(true);a.push_back(move(p));}else{has[i]=true;a[i]=move(p);}}mpz_class get(){mpz_class z=1;for(size_t i=0;i<a.size();i++)if(has[i])z*=a[i];return z;}};
double log2z(const mpz_class&x){long e;double f=mpz_get_d_2exp(&e,x.get_mpz_t());return log2(f)+e;}
int main(int argc,char**argv){sec();readEvents(argv[1]);AState a(readAM(argv[2])),b(readAM(argv[3]));long long power=8LL*((long long)filesystem::file_size(argv[2])-(long long)filesystem::file_size(argv[3]));
 BigProd P,Q;long double la=0,lb=0;size_t dif=0;auto add=[&](mpz_class z,bool top){auto n=mpz_scan1(z.get_mpz_t(),0);power+=top?(long long)n:-(long long)n;z>>=n;(top?P:Q).mul(move(z));};
 for(auto v:x){auto y=a.prob(v),z=b.prob(v);la+=log2z(y.d)-log2z(y.n);lb+=log2z(z.d)-log2z(z.n);if(y.n*z.d!=z.n*y.d){dif++;add(y.d,true);add(z.n,true);add(y.n,false);add(z.d,false);}a.observe(v);b.observe(v);}
 auto p=P.get(),q=Q.get();if(power>=0)p<<=power;else q<<=-power;int cmp=mpz_cmp(p.get_mpz_t(),q.get_mpz_t());cout<<setprecision(16)<<"{\"old_bits\":"<<(double)la<<",\"new_bits\":"<<(double)lb<<",\"changed_events\":"<<dif<<",\"old_wire\":"<<filesystem::file_size(argv[2])<<",\"new_wire\":"<<filesystem::file_size(argv[3])<<",\"exact_cmp_new_vs_old\":"<<cmp<<",\"seconds\":"<<sec()<<"}\n";
}
