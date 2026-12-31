#include <unistd.h>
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
string key(const E&e){string s=to_string(e.a)+"_"+to_string(e.b)+"_"+to_string(e.global);for(int a:e.state_a)s+=","+to_string(a);return s;}

vector<U> HN,HC,HB;
void prepare_counts(){HN.assign(K,0);HC.assign((size_t)K*256,0);HB.assign((size_t)K*256,0);for(auto v:x){size_t i=(size_t)v.q*256+v.y;if(HB[i])assert(HB[i]==v.b);else HB[i]=v.b;HN[v.q]++;HC[i]++;}}
vector<R> direct_evidence(const E&e){
 vector<R>Z(K);for(int q=0;q<K;q++){
  int a=e.state_a.empty()?e.a:e.state_a[q],s=max(-a,0);mpz_class alpha=mpz_class(1)<<(a+s),step=mpz_class(1)<<s,step64=step<<64;BigProd2 P,Q;long long power=-64LL*HN[q];
  auto add=[&](mpz_class z,bool top){auto p=mpz_scan1(z.get_mpz_t(),0);power+=top?(long long)p:-(long long)p;z>>=p;(top?P:Q).mul(move(z));};
  for(int y=0;y<256;y++){size_t i=(size_t)q*256+y;U n=HC[i];if(!n)continue;mpz_class z=alpha*HB[i];for(U j=0;j<n;j++){add(z,true);z+=step64;}}
  mpz_class z=alpha;for(U j=0;j<HN[q];j++){add(z,false);z+=step;}
  auto p=P.get(),d=Q.get();if(power>=0)p<<=power;else d<<=-power;Z[q]={move(p),move(d)};
 }return Z;
}
vector<R> one(const E&e){if(!e.global)return direct_evidence(e);
 vector<Acc>A(K);vector<U>N(K),C((size_t)K*256),Y(256);U t=0;
 for(auto v:x){int q=v.q,y=v.y,a=e.state_a.empty()?e.a:e.state_a[q],b=e.b,s=max(0,-a);if(e.global)s=max(s,-b);
   mpz_class al=mpz_class(1)<<(a+s),D=al+(mpz_class(N[q])<<s),C0=mpz_class(C[(size_t)q*256+y])<<s;
   if(e.global){D+=mpz_class(t)<<(b+s);C0+=mpz_class(Y[y])<<(b+s);}
   mpz_class n0=al*mpz_class(v.b)+(C0<<64),d0=D<<64,g;mpz_gcd(g.get_mpz_t(),n0.get_mpz_t(),d0.get_mpz_t());n0/=g;d0/=g;A[q].n.mul(move(n0));A[q].d.mul(move(d0));N[q]++;C[(size_t)q*256+y]++;Y[y]++;t++;
 }
 vector<R>Z(K);for(int q=0;q<K;q++)Z[q]={A[q].n.get(),A[q].d.get()};return Z;
}
vector<R> cached(const E&e,string dir,int &hits,int &miss){
 // Cache namespace must be exact event SHA from the caller; no cache reuse
 // without it, and state-specific BAS overrides deliberately computed directly.
 string path=(!dir.empty()&&e.state_a.empty())?dir+"/"+key(e)+".bin":"";
 if(!path.empty()&&filesystem::exists(path)){FILE*f=fopen(path.c_str(),"rb");assert(f);int k,t;assert(fread(&k,4,1,f)==1&&fread(&t,4,1,f)==1&&k==K&&t==T);vector<R>Z(K);for(auto&r:Z){assert(mpz_inp_raw(r.n.get_mpz_t(),f)&&mpz_inp_raw(r.d.get_mpz_t(),f)&&r.n>0&&r.d>0);}assert(fgetc(f)==EOF);fclose(f);hits++;return Z;}
 auto Z=one(e);miss++;if(!path.empty()){filesystem::create_directories(dir);string tmp=path+".tmp."+to_string(getpid());FILE*f=fopen(tmp.c_str(),"wb");assert(f);fwrite(&K,4,1,f);fwrite(&T,4,1,f);for(auto&r:Z){assert(mpz_out_raw(f,r.n.get_mpz_t())&&mpz_out_raw(f,r.d.get_mpz_t()));}fclose(f);filesystem::rename(tmp,path);}return Z;
}
double l2(const mpz_class&x){long e;double f=mpz_get_d_2exp(&e,x.get_mpz_t());return log2(f)+e;}
int main(int argc,char**argv){sec();readEvents(argv[1]);prepare_counts();M a=parse(argv[2]),b=parse(argv[3]);vector<E>E0;vector<int>A,B;map<string,int>idx;
 auto put=[&](const M&m,bool first){for(auto &e:m.e){string s=key(e);if(!idx.count(s)){idx[s]=E0.size();E0.push_back(e);A.push_back(0);B.push_back(0);}int j=idx[s];(first?A:B)[j]+=e.k;}};put(a,true);put(b,false);
 int hits=0,miss=0;vector<vector<R>>F;for(auto&e:E0)F.push_back(cached(e,argc>4?argv[4]:"",hits,miss));
 int J=E0.size();BigProd2 P,Q;long long power=8LL*((long long)filesystem::file_size(argv[2])-(long long)filesystem::file_size(argv[3]));
 auto add=[&](mpz_class z,bool top){auto n=mpz_scan1(z.get_mpz_t(),0);power+=top?(long long)n:-(long long)n;z>>=n;(top?P:Q).mul(move(z));};long double la=0,lb=0;
 for(int q=0;q<K;q++){vector<mpz_class>pre(J+1),suf(J+1);pre[0]=1;suf[J]=1;for(int i=0;i<J;i++)pre[i+1]=pre[i]*F[i][q].d;for(int i=J;i--;)suf[i]=suf[i+1]*F[i][q].d;
  mpz_class na=0,nb=0;for(int i=0;i<J;i++){mpz_class z=F[i][q].n*pre[i]*suf[i+1];if(A[i])na+=z*A[i];if(B[i])nb+=z*B[i];}assert(na>0&&nb>0);double d=l2(pre[J])+8;la+=d-l2(na);lb+=d-l2(nb);if(na!=nb){add(nb,true);add(na,false);}}
 auto p=P.get(),z=Q.get();if(power>=0)p<<=power;else z<<=-power;int c=mpz_cmp(p.get_mpz_t(),z.get_mpz_t());cout<<setprecision(16)<<"{\"old_bits\":"<<(double)la<<",\"new_bits\":"<<(double)lb<<",\"old_wire\":"<<filesystem::file_size(argv[2])<<",\"new_wire\":"<<filesystem::file_size(argv[3])<<",\"exact_cmp_new_vs_old\":"<<c<<",\"seconds\":"<<sec()<<",\"unique_experts\":"<<J<<",\"cache_hits\":"<<hits<<",\"cache_miss\":"<<miss<<"}\n";
}
