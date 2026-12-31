#define main integer_training_main
#include "integer_attention_train.cpp"
#undef main

struct Bay{int def;vector<int> exp;};
Bay readBay(string p){ifstream f(p,ios::binary);char tag[4];f.read(tag,4);assert(string(tag,4)=="BAS1");int16_t e;uint16_t n;f.read((char*)&e,2);f.read((char*)&n,2);Bay m{e,vector<int>(K,e)};set<int> seen;for(int i=0;i<n;i++){uint16_t q;int16_t a;f.read((char*)&q,2);f.read((char*)&a,2);assert(q<K&&seen.insert(q).second);m.exp[q]=a;}assert(f&&f.peek()==EOF);return m;}
vector<Rat> bayrat(const Bay&m){vector<U>N(K),C(256*K);vector<Rat>R;for(auto [q,y,b]:x){int e=m.exp[q];V a=e>=0?(V)1<<e:1,s=e<0?(V)1<<(-e):1;V z=a+s*N[q],v=a*b+((s*C[q*256+y])<<64);R.push_back({v,z<<64});N[q]++;C[q*256+y]++;}return R;}
vector<Rat> atrat(const Model&m){auto S=stats(m);vector<Rat>R;for(int i=0;i<T;i++)R.push_back(rat(x[i],S.Z[i],S.A[i],m.g));return R;}
double rloss(const vector<Rat>&R){long double s=0;for(auto r:R)s+=log2l((long double)r.d)-log2l((long double)r.n);return (double)s;}
int cmpRat(const vector<Rat>&a,int wa,const vector<Rat>&b,int wb){assert(a.size()==b.size());Prod p,q;long long exp=8LL*(wa-wb);auto add=[&](V v,bool top){int k=ctz(v);exp+=top?k:-k;v>>=k;if(v>1)(top?p:q).mul(v);};for(int t=0;t<T;t++){auto u=a[t],v=b[t];if(u.n==v.n&&u.d==v.d)continue;add(v.n,true);add(u.d,true);add(u.n,false);add(v.d,false);}mpz_class P=p.get(),Q=q.get();if(exp>=0)P<<=exp;else Q<<=-exp;return mpz_cmp(P.get_mpz_t(),Q.get_mpz_t());}
int sizefile(string p){ifstream f(p,ios::ate|ios::binary);return f.tellg();}
int main(int argc,char**argv){sec();readEvents(argv[1]);cout<<setprecision(15);Model OFF;auto old=atrat(OFF);int ow=0;cout<<"BASE "<<rloss(old)<<endl;
 for(int i=2;i<argc;i++){string p=argv[i];if(p.rfind("RAW:",0)==0){int ow0=ow;int oldT=T;readEvents(p.substr(4));assert(oldT==T);Model OFF;auto r=atrat(OFF);int w=stoi(argv[++i]);int c=cmpRat(old,ow0,r,w);cout<<"FULL_RAW NLL "<<rloss(r)<<" extra_wire "<<w<<" exact_vs_incumbent "<<c<<" total_wall "<<sec()<<endl;if(c>0){old=move(r);ow=w;}continue;}ifstream f(p,ios::binary);char tag[4];f.read(tag,4);vector<Rat>r;int w=sizefile(p)+8;
 if(string(tag,4)=="BAS1")r=bayrat(readBay(p));else r=atrat(readModel(p));int c=cmpRat(old,ow,r,w);cout<<p<<" NLL "<<rloss(r)<<" extra_wire "<<w<<" exact_vs_incumbent "<<c<<" total_wall "<<sec()<<endl;if(c>0){old=move(r);ow=w;}}
}
