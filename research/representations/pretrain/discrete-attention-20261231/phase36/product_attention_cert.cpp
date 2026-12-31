// General exact product-of-incidence factors; merged intersection expansion
// only when its support-row memory does not exceed direct state dictionary.
// Exact direct fallback for arbitrary many factors/large support.
#define main integer_training_main
#include "integer_attention_train.cpp"
#undef main
struct Factor{int e;vector<uint8_t>u,v;};
struct Term{int e;mpz_class a;vector<uint8_t>u,v;};
struct AM{vector<int>alpha;vector<Factor>f;bool product=false;};
uint16_t get16(istream&f){uint16_t a;f.read((char*)&a,2);assert(f);return a;}
int16_t geti16(istream&f){return (int16_t)get16(f);}
vector<uint8_t> setread(istream&f){int m=f.get();vector<uint8_t>s(K);if(m==2)fill(s.begin(),s.end(),1);else if(m==0||m==3){if(m==3)fill(s.begin(),s.end(),1);int n=get16(f);for(int i=0;i<n;i++){int q=get16(f);assert(q<K&&s[q]==(m==3));s[q]=(m==0);}}else{assert(m==1);for(int i=0;i<K;i++){static int b=0;if(i%8==0)b=f.get();s[i]=(b>>(i%8))&1;}}assert(f);return s;}
AM bayread(istream&f){char t[4];f.read(t,4);assert(string(t,4)=="BAS1");int e=geti16(f),n=get16(f);AM m{vector<int>(K,e),{},false};set<int>S;for(int i=0;i<n;i++){int q=get16(f),a=geti16(f);assert(q<K&&S.insert(q).second);m.alpha[q]=a;}return m;}
AM readAM(string p){ifstream f(p,ios::binary);char t[4];f.read(t,4);f.seekg(0);string tag(t,4);if(tag=="BAS1"){auto m=bayread(f);assert(f.peek()==EOF);return m;}assert(tag=="AQM1"||tag=="APM1");f.seekg(4);int n=get16(f);auto st=f.tellg();AM m=bayread(f);assert(f.tellg()-st==n);m.product=tag=="APM1";int k=get16(f);for(int i=0;i<k;i++){int e=geti16(f);auto v=setread(f),u=setread(f);m.f.push_back({e,move(u),move(v)});}assert(f.peek()==EOF);return m;}
using Support=pair<vector<uint8_t>,vector<uint8_t>>;
struct Dyadic{int e=0;mpz_class a=0;};
void add(Dyadic&d,mpz_class a,int e){if(!a)return;if(!d.a){d={e,a};return;}int p=min(d.e,e);d.a=(d.a<<(d.e-p))+(a<<(e-p));d.e=p;}
bool useful(const Support&s){return count(s.first.begin(),s.first.end(),1)&&count(s.second.begin(),s.second.end(),1);}
Support meet(const Support&a,const Factor&b){Support s=a;for(int q=0;q<K;q++){s.first[q]&=b.u[q];s.second[q]&=b.v[q];}return s;}
struct BigRat{mpz_class n,d;};
struct ProductState{
 AM m;vector<Term>terms;vector<U>N,C,Nf,Cf;bool direct=false;int minprod=0;
 ProductState(AM a):m(move(a)),N(K),C(size_t(K)*256){
  map<Support,Dyadic>M;
  for(auto&f:m.f){
   auto old=M;Support key={f.u,f.v};if(useful(key))add(M[key],1,f.e);
   if(m.product)for(auto&[s,d]:old){auto z=meet(s,f);if(useful(z))add(M[z],d.a,d.e+f.e);}
   // Actual dense local count rows cost K; if further expansion already
   // exceeds K rows, direct key histogram is the bounded memory fallback.
   if(M.size()>size_t(K)){direct=true;break;}
  }
  if(!direct){for(auto&[s,d]:M)terms.push_back({d.e,move(d.a),s.first,s.second});Nf.resize(terms.size());Cf.resize(terms.size()*256);}
  else for(auto&f:m.f)if(f.e<0)minprod+=f.e;
 }
 BigRat prob(Event p){
  int q=p.q,y=p.y,e=m.alpha[q],s=max(0,-e);
  if(!direct){for(auto&f:terms)if(f.u[q])s=max(s,-f.e);}
  else{s=max(s,-minprod);}
  mpz_class alpha=mpz_class(1)<<(e+s),Z=alpha+(mpz_class(N[q])<<s),A=mpz_class(C[size_t(q)*256+y])<<s;
  if(!direct){for(size_t j=0;j<terms.size();j++)if(terms[j].u[q]){
   int b=terms[j].e+s;Z+=(terms[j].a*mpz_class(Nf[j]))<<b;A+=(terms[j].a*mpz_class(Cf[j*256+y]))<<b;
  }}else{
   for(int k=0;k<K;k++)if(N[k]){
    mpz_class z=1;int ex=0;
    if(m.product){for(auto&f:m.f)if(f.u[q]&&f.v[k]){
      int r=min(0,f.e);z*=((mpz_class(1)<<(-r))+(mpz_class(1)<<(f.e-r)));ex+=r;
    }z-=(mpz_class(1)<<(-ex));}
    else{ex=minprod;z=0;for(auto&f:m.f)if(f.u[q]&&f.v[k])z+=mpz_class(1)<<(f.e-ex);}
    if(z==0)continue;assert(ex+s>=0);Z+=(z*mpz_class(N[k]))<<(ex+s);A+=(z*mpz_class(C[size_t(k)*256+y]))<<(ex+s);
   }
  }
  mpz_class num=alpha*mpz_class(p.b)+(A<<64),den=Z<<64;assert(num>0&&num<=den);return {move(num),move(den)};
 }
 void observe(Event p){N[p.q]++;C[size_t(p.q)*256+p.y]++;if(!direct)for(size_t j=0;j<terms.size();j++)if(terms[j].v[p.q]){Nf[j]++;Cf[j*256+p.y]++;}}
};
struct Product{vector<mpz_class>a;vector<bool>h;void mul(mpz_class p){if(p==1)return;size_t i=0;while(i<h.size()&&h[i]){p*=a[i];h[i]=false;i++;}if(i==h.size()){h.push_back(true);a.push_back(move(p));}else{h[i]=true;a[i]=move(p);}}mpz_class get(){mpz_class z=1;for(size_t i=0;i<h.size();i++)if(h[i])z*=a[i];return z;}};
double logz(const mpz_class&x){long e;double f=mpz_get_d_2exp(&e,x.get_mpz_t());return log2(f)+e;}
int main(int argc,char**argv){sec();readEvents(argv[1]);ProductState a(readAM(argv[2])),b(readAM(argv[3]));long long power=8LL*((long long)filesystem::file_size(argv[2])-(long long)filesystem::file_size(argv[3]));
 Product P,Q;long double la=0,lb=0;size_t dif=0;auto add=[&](mpz_class z,bool top){auto n=mpz_scan1(z.get_mpz_t(),0);power+=top?(long long)n:-(long long)n;z>>=n;(top?P:Q).mul(move(z));};
 for(auto v:x){auto y=a.prob(v),z=b.prob(v);la+=logz(y.d)-logz(y.n);lb+=logz(z.d)-logz(z.n);if(y.n*z.d!=z.n*y.d){dif++;add(y.d,true);add(z.n,true);add(y.n,false);add(z.d,false);}a.observe(v);b.observe(v);}
 auto p=P.get(),q=Q.get();if(power>=0)p<<=power;else q<<=-power;int cmp=mpz_cmp(p.get_mpz_t(),q.get_mpz_t());cout<<setprecision(16)<<"{\"old_bits\":"<<(double)la<<",\"new_bits\":"<<(double)lb<<",\"changed_events\":"<<dif<<",\"old_wire\":"<<filesystem::file_size(argv[2])<<",\"new_wire\":"<<filesystem::file_size(argv[3])<<",\"exact_cmp_new_vs_old\":"<<cmp<<",\"old_direct\":"<<(a.direct?"true":"false")<<",\"new_direct\":"<<(b.direct?"true":"false")<<",\"old_terms\":"<<a.terms.size()<<",\"new_terms\":"<<b.terms.size()<<",\"seconds\":"<<sec()<<"}"<<endl;
}
