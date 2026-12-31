#include <bits/stdc++.h>
#include <gmpxx.h>
#include <sys/resource.h>
using namespace std;using U=uint64_t;
namespace ppm_native {using U=uint32_t;
struct Rec{U a,b,c;};static_assert(sizeof(Rec)==12);
struct PPM{
 vector<Rec> r;U used=2;int D;uint64_t dropped=0;
 PPM(size_t cap,int d):r(cap/sizeof(Rec)),D(d){assert(r.size()>2&&r.size()<=UINT32_MAX);}
 U alloc(Rec v){if(used>=r.size())return 0;r[used]=v;return used++;}
 U getchild(U p,int y,bool make){
  for(U k=r[p].a;k;k=r[k].a)if(r[k].c==(U)y)return r[k].b;
  if(!make||used+2>r.size())return 0;U c=alloc({0,0,0}),k=alloc({r[p].a,c,(U)y});r[p].a=k;return c;
 }
 void update(U p,int y){for(U k=r[p].b;k;k=r[k].a)if(r[k].c==(U)y){r[k].b++;r[p].c++;return;}
  U k=alloc({r[p].b,1,(U)y});if(k){r[p].b=k;r[p].c++;}else dropped++;
 }
 vector<U> path(const vector<uint8_t>&v,size_t t,bool make){vector<U>P{1};for(int j=1;j<=D&&j<=t;j++){U k=getchild(P.back(),v[t-j],make);if(!k)break;P.push_back(k);}return P;}
 // Every output probability is product of positive rational escape factors.
 double logp(const vector<U>&P,int y){
  array<bool,256>excluded{};int av=256;double lp=0;
  for(int i=(int)P.size()-1;i>=0;i--){U p=P[i],n=0,d=0,c=0;for(U k=r[p].b;k;k=r[k].a)if(!excluded[r[k].c]){n+=r[k].b;d++;if(r[k].c==(U)y)c=r[k].b;}
   if(!d)continue;if(c)return lp+log2((double)c)-log2((double)n+(d==av?0:d));
   assert(d<av);lp+=log2((double)d)-log2((double)n+d);
   for(U k=r[p].b;k;k=r[k].a)if(!excluded[r[k].c]){excluded[r[k].c]=true;av--;}
  }
  assert(av>0&&!excluded[y]);return lp-log2((double)av);
 }
 void observe(const vector<uint8_t>&v,size_t t){U p=1;update(p,v[t]);for(int j=1;j<=D&&j<=t;j++){U k=getchild(p,v[t-j],true);if(!k){dropped++;break;}p=k;update(p,v[t]);}}
};
}
using Z=mpz_class;using Q=mpq_class;
Q frac(U n,U d){assert(d);Q x((unsigned long)n,(unsigned long)d);x.canonicalize();return x;}
struct Reader{vector<uint8_t>d;size_t p=0;Reader(string f){ifstream in(f,ios::binary);d.assign(istreambuf_iterator<char>(in),{});}Reader(vector<uint8_t>x):d(move(x)){} U u(int n){assert(p+n<=d.size());U z=0;for(int j=0;j<n;j++)z|=U(d[p++])<<(8*j);return z;}vector<uint8_t> take(size_t n){assert(p+n<=d.size());auto a=vector<uint8_t>(d.begin()+p,d.begin()+p+n);p+=n;return a;}string tag(){auto a=take(4);return string(a.begin(),a.end());}};
struct Base{int K,M,root,w;vector<uint16_t>g16;vector<uint32_t>g32,o;vector<uint8_t>Qv,order;
 Base(string file,const vector<uint8_t>&cp){Reader r(file);assert(r.tag()=="BCM1");auto b=r.take(r.u(4));assert(b==cp);K=r.u(4);M=r.u(4);root=r.u(4);w=r.u(1);assert(K>0&&M>0&&root<K&&(w==2||w==4));
  size_t n=(size_t)K*256;if(w==2){g16.resize(n);for(auto&x:g16)x=r.u(2);}else{g32.resize(n);for(auto&x:g32)x=r.u(4);}o.resize(K);for(auto&x:o){x=r.u(4);assert(x<M);}Qv=r.take((size_t)(M+1)*255);order=r.take((size_t)(M+1)*256);assert(r.p==r.d.size());}
 int cls(int q)const{return q==K?M:o[q];}
 int go(int q,uint8_t y)const{size_t j=(size_t)(q==K?root:q)*256+y;return w==2?g16[j]:g32[j];}
 U num(int q,int y)const{const uint8_t*v=Qv.data()+(size_t)cls(q)*255;int h=1;U p=1;for(int j=7;j>=0;j--){int bit=(y>>j)&1;int z=v[h-1];p*=bit?z:256-z;h=2*h+bit;}return p;}
 const uint8_t*rank(int q)const{return order.data()+(size_t)cls(q)*256;}
};
struct Expert{int a,g,b,k,ppm=-1;uint32_t slots=0;};
struct Model{vector<uint8_t>base;vector<Expert>e;Model(string cp){Reader r(cp);assert(r.tag()=="IAC1");base=r.take(r.u(4));string tag=r.tag();assert(tag=="APX1"||tag=="AEX1");int n=r.u(2),tot=0,p=0;for(int j=0;j<n;j++){int a=(int16_t)r.u(2),g=r.u(1),b=0;uint32_t slots=0;assert(g>=0&&g<=2);if(g==1)b=(int16_t)r.u(2);if(g==2)slots=r.u(4);int k=r.u(2);assert(k>0);tot+=k;e.push_back({a,g,b,k,g==2?p++:-1,slots});}assert(tot==256&&r.p==r.d.size());}};
struct Rat{Z n,d;};
Z lcmz(const Z&a,const Z&b){Z z;mpz_lcm(z.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return z;}
struct SparseLaw{Z D,uniform;array<Z,256>n;array<bool,256>seen{}; const Z&at(int y)const{return seen[y]?n[y]:uniform;}};
SparseLaw ppm_law(ppm_native::PPM&m,const vector<uint8_t>&v){auto P=m.path(v,v.size(),false);array<bool,256>seen{};vector<pair<int,Q>>out;int av=256;Q R=1;for(int i=(int)P.size()-1;i>=0&&av;i--){auto p=P[i];uint32_t n=0,d=0;vector<pair<int,uint32_t>>z;
  for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){n+=m.r[k].b;d++;z.push_back({m.r[k].c,m.r[k].b});}
  if(!d)continue;uint32_t den=n+(d==av?0:d);for(auto[y,c]:z){Q a=R*frac(c,den);out.push_back({y,move(a)});seen[y]=true;av--;}
  if(av)R*=frac(d,den);
 }
 Q uniform=av?R/av:Q(0);Z D=uniform.get_den();for(auto&[y,p]:out)D=lcmz(D,p.get_den());SparseLaw l;l.D=D;l.uniform=uniform.get_num()*(D/uniform.get_den());Z check=l.uniform*av;
 for(auto&[y,p]:out){l.seen[y]=true;l.n[y]=p.get_num()*(D/p.get_den());check+=l.n[y];}assert(check==D);return l;
}
Rat ppm_scalar(ppm_native::PPM&m,const vector<uint8_t>&v,int y){auto P=m.path(v,v.size(),false);array<bool,256>seen{};int av=256;Z n=1,d=1;bool done=false;
 for(int i=(int)P.size()-1;i>=0&&!done;i--){auto p=P[i];uint32_t nn=0,dd=0,c=0;for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){nn+=m.r[k].b;dd++;if(m.r[k].c==(uint32_t)y)c=m.r[k].b;}
  if(!dd)continue;if(c){n*=c;d*=nn+(dd==av?0:dd);done=true;break;}assert(dd<av);n*=dd;d*=nn+dd;for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){seen[m.r[k].c]=true;av--;}}
 if(!done){assert(av>0&&!seen[y]);d*=av;}Z g;mpz_gcd(g.get_mpz_t(),n.get_mpz_t(),d.get_mpz_t());return {n/g,d/g};}
struct Co{Z A,L,G,D;};
struct Dec{
 Model m;Base B;int q;vector<U>N,C,Y;vector<vector<Z>>W;vector<unique_ptr<ppm_native::PPM>>P;vector<uint8_t>raw;size_t maxbits=0,candidate_cells=0;
 Dec(string cp,string abi):m(cp),B(abi,m.base),q(B.K),N(B.K+1),C((size_t)(B.K+1)*256),Y(256),W(B.K+1){for(auto&e:m.e)if(e.g==2)P.push_back(make_unique<ppm_native::PPM>((size_t)e.slots*12,e.a));}
 vector<Z>&weight(){auto &w=W[q];if(w.empty())for(auto&e:m.e)w.emplace_back(e.k);return w;}
 Co coeff(const Expert&e){int s=max(0,-e.a);if(e.g==1)s=max(s,-e.b);Z A=Z(1)<<(e.a+s),L=Z(1)<<(64+s),G=e.g==1?Z(1)<<(64+e.b+s):Z(0);Z D=(A+(Z(N[q])<<s))<<64;if(e.g==1)D+=(Z(raw.size())<<(64+e.b+s));return {A,L,G,D};}
 void commit(int y,vector<Rat>&r){auto &w=weight();Z D=1;for(auto&z:r)D=lcmz(D,z.d);Z g=0;for(size_t j=0;j<w.size();j++){w[j]*=r[j].n*(D/r[j].d);mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),w[j].get_mpz_t());}assert(g>0);for(auto&z:w){z/=g;maxbits=max(maxbits,mpz_sizeinbase(z.get_mpz_t(),2));}
  advance(y);
 }
 void advance(int y){N[q]++;C[(size_t)q*256+y]++;Y[y]++;raw.push_back(y);for(auto&p:P)p->observe(raw,raw.size()-1);q=B.go(q,y);}
 void observe(int y){U b=B.num(q,y);vector<Rat>r;for(auto&e:m.e){if(e.g==2)r.push_back(ppm_scalar(*P[e.ppm],raw,y));else{auto c=coeff(e);r.push_back({c.A*b+c.L*C[(size_t)q*256+y]+c.G*Y[y],c.D});}}commit(y,r);}
 int step(){auto &w=weight();vector<Co>co;vector<SparseLaw>pl;vector<Z>D;for(auto&e:m.e){if(e.g==2){pl.push_back(ppm_law(*P[e.ppm],raw));co.push_back({0,0,0,pl.back().D});D.push_back(pl.back().D);}else{co.push_back(coeff(e));D.push_back(co.back().D);}}
  Z den=1;for(auto&d:D)den=lcmz(den,d);Z A=0,L=0,G=0;vector<Z>pc;size_t pi=0;for(size_t j=0;j<m.e.size();j++){Z c=w[j]*(den/D[j]);if(m.e[j].g==2){pc.push_back(move(c));pi++;}else{A+=c*co[j].A;L+=c*co[j].L;G+=c*co[j].G;}}
  array<bool,256>S{};for(int y=0;y<256;y++){if((L!=0&&C[(size_t)q*256+y])||(G!=0&&Y[y]))S[y]=true;for(auto&l:pl)if(l.seen[y])S[y]=true;}
  if(A!=0){auto o=B.rank(q);for(int j=0;j<256;j++)if(!S[o[j]]){S[o[j]]=true;break;}}else for(int y=0;y<256;y++)if(!S[y]){S[y]=true;break;}
  int best=-1;Z val=0;for(int y=0;y<256;y++)if(S[y]){candidate_cells++;Z v=A*B.num(q,y)+L*C[(size_t)q*256+y]+G*Y[y];for(size_t k=0;k<pl.size();k++)v+=pc[k]*pl[k].at(y);if(best<0||v>val){best=y;val=move(v);}}assert(best>=0);
  U b=B.num(q,best);vector<Rat>r;pi=0;for(size_t j=0;j<m.e.size();j++){if(m.e[j].g==2){r.push_back({pl[pi].at(best),pl[pi].D});pi++;}else{auto&c=co[j];r.push_back({c.A*b+c.L*C[(size_t)q*256+best]+c.G*Y[best],c.D});}}commit(best,r);return best;
 }
};
// Directed 64-bit dyadic endpoints. Positive only; no floating decisions.
using V128=__uint128_t;
struct Dy{U m=0;int64_t e=0;};
int bitsU(U x){return x?64-__builtin_clzll(x):0;}
int bitsV(V128 x){U hi=x>>64;return hi?64+bitsU(hi):bitsU((U)x);}
Dy norm(V128 x,int64_t e,bool up){if(!x)return {};int s=max(0,bitsV(x)-64);if(s){V128 low=x>>s,mask=(V128(1)<<s)-1;if(up&&(x&mask))low++;x=low;e+=s;if(x>>64){x=(x>>1)+((up&&(x&1))?1:0);e++;}}assert(!(x>>64));return {(U)x,e};}
Dy mul(Dy a,Dy b,bool up){return norm(V128(a.m)*b.m,a.e+b.e,up);}
Dy add(Dy a,Dy b,bool up){if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)swap(a,b);int64_t d=a.e-b.e;U lo=0;if(d<64){lo=b.m>>d;if(up&&d&&(b.m&((U(1)<<d)-1)))lo++;}else if(up)lo=1;return norm(V128(a.m)+lo,a.e,up);}
int cmp(Dy a,Dy b){if(!a.m||!b.m)return (a.m>0)-(b.m>0);int64_t A=a.e+bitsU(a.m),B=b.e+bitsU(b.m);if(A!=B)return A>B?1:-1;if(a.e>=b.e){V128 x=V128(a.m)<<(a.e-b.e);return (x>V128(b.m))-(x<V128(b.m));}V128 y=V128(b.m)<<(b.e-a.e);return (V128(a.m)>y)-(V128(a.m)<y);}
Dy dyratio(const Z&n,const Z&d,bool up){assert(n>=0&&d>0);if(n==0)return {};int64_t s=64+(int64_t)mpz_sizeinbase(d.get_mpz_t(),2)-(int64_t)mpz_sizeinbase(n.get_mpz_t(),2);Z a=n,b=d;if(s>=0)a<<=s;else b<<=-s;Z q,r;mpz_fdiv_qr(q.get_mpz_t(),r.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());if(up&&r!=0)q++;assert(mpz_sizeinbase(q.get_mpz_t(),2)<=66);Z h=q>>64;V128 z=(V128(mpz_get_ui(h.get_mpz_t()))<<64)|mpz_get_ui(q.get_mpz_t());return norm(z,-s,up);}
struct I{Dy lo,hi;};
I iz(U n){return {{n,0},{n,0}};}
I ir(const Z&n,const Z&d){return {dyratio(n,d,false),dyratio(n,d,true)};}
I ia(I a,I b){return {add(a.lo,b.lo,false),add(a.hi,b.hi,true)};}
I im(I a,I b){return {mul(a.lo,b.lo,false),mul(a.hi,b.hi,true)};}
struct BDec:Dec{
 vector<vector<I>> IW;vector<vector<Z>>snap;vector<vector<vector<Z>>> logs;vector<uint8_t>bounded,promoted;
 size_t fixed_steps=0,small_steps=0,promote_steps=0,ambiguity=0,logs_peak=0,log_factor_bits=0,logs_count=0;
 BDec(string cp,string abi):Dec(cp,abi),IW(B.K+1),snap(B.K+1),logs(B.K+1),bounded(B.K+1),promoted(B.K+1){}
 void switch_if_needed(int state){if(bounded[state]||promoted[state]||W[state].empty())return;bool big=false;for(auto&w:W[state])big|=mpz_sizeinbase(w.get_mpz_t(),2)>64;if(!big)return;
  bounded[state]=1;auto &z=IW[state];for(auto&w:W[state])z.push_back(ir(w,Z(1)));snap[state]=move(W[state]);W[state].clear();logs[state].resize(m.e.size());
 }
 vector<I>& iw(){return IW[q];}
 void bcommit(int y,vector<Rat>&r){auto &w=iw();Z D=1;for(auto&z:r)D=lcmz(D,z.d);vector<Z>f;for(auto&z:r)f.push_back(z.n*(D/z.d));Z g=0;for(auto&z:f)mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),z.get_mpz_t());if(g>1)for(auto&z:f)z/=g;
  int64_t scale=LLONG_MIN;for(size_t j=0;j<w.size();j++){w[j]=im(w[j],ir(f[j],Z(1)));scale=max(scale,w[j].hi.e);log_factor_bits+=mpz_sizeinbase(f[j].get_mpz_t(),2);logs_count++;logs[q][j].push_back(move(f[j]));}logs_peak=max(logs_peak,logs_count);
  for(auto&z:w){z.lo.e-=scale;z.hi.e-=scale;}advance(y);
 }
 void promote(){assert(bounded[q]&&!promoted[q]);promoted[q]=1;auto &w=W[q];w=move(snap[q]);Z g=0;for(size_t j=0;j<w.size();j++){auto&a=logs[q][j]; // balanced exact factor product
   vector<Z>cur=move(a);for(auto&z:cur){logs_count--;log_factor_bits-=mpz_sizeinbase(z.get_mpz_t(),2);}while(cur.size()>1){vector<Z>n;for(size_t i=0;i<cur.size();i+=2)if(i+1<cur.size())n.push_back(cur[i]*cur[i+1]);else n.push_back(move(cur[i]));cur=move(n);}if(!cur.empty())w[j]*=cur[0];mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),w[j].get_mpz_t());}assert(g>0);for(auto&z:w)z/=g;logs[q].clear();IW[q].clear();
 }
 void observe(int y){int old=q;if(!bounded[q]||promoted[q]){Dec::observe(y);switch_if_needed(old);return;}U b=B.num(q,y);vector<Rat>r;for(auto&e:m.e){if(e.g==2)r.push_back(ppm_scalar(*P[e.ppm],raw,y));else{auto c=coeff(e);r.push_back({c.A*b+c.L*C[(size_t)q*256+y]+c.G*Y[y],c.D});}}bcommit(y,r);}
 int step(){int old=q;if(!bounded[q]||promoted[q]){if(promoted[q])promote_steps++;else small_steps++;int y=Dec::step();switch_if_needed(old);return y;}
  auto &w=iw();vector<Co>co;vector<SparseLaw>pl;vector<I>pw;I A{},L{},G{};for(size_t j=0;j<m.e.size();j++){auto&e=m.e[j];if(e.g==2){pl.push_back(ppm_law(*P[e.ppm],raw));co.push_back({0,0,0,pl.back().D});pw.push_back(im(w[j],ir(Z(1),pl.back().D)));}else{co.push_back(coeff(e));auto&c=co.back();A=ia(A,im(w[j],ir(c.A,c.D)));L=ia(L,im(w[j],ir(c.L,c.D)));G=ia(G,im(w[j],ir(c.G,c.D)));}}
  array<bool,256>S{};for(int y=0;y<256;y++){if((L.hi.m&&C[(size_t)q*256+y])||(G.hi.m&&Y[y]))S[y]=true;for(auto&l:pl)if(l.seen[y])S[y]=true;}
  if(A.hi.m){auto o=B.rank(q);for(int j=0;j<256;j++)if(!S[o[j]]){S[o[j]]=true;break;}}else for(int y=0;y<256;y++)if(!S[y]){S[y]=true;break;}
  int best=-1;array<I,256>score{};for(int y=0;y<256;y++)if(S[y]){candidate_cells++;I v=ia(ia(im(A,iz(B.num(q,y))),im(L,iz(C[(size_t)q*256+y]))),im(G,iz(Y[y])));for(size_t j=0;j<pl.size();j++)v=ia(v,im(pw[j],ir(pl[j].at(y),Z(1))));score[y]=v;if(best<0||cmp(v.lo,score[best].lo)>0)best=y;}
  bool ok=best>=0;for(int y=0;y<256&&ok;y++)if(S[y]&&y!=best){int c=cmp(score[best].lo,score[y].hi);if(c<0||(c==0&&y<best))ok=false;}
  if(!ok){ambiguity++;promote();promote_steps++;return Dec::step();}
  fixed_steps++;U b=B.num(q,best);vector<Rat>r;int pi=0;for(size_t j=0;j<m.e.size();j++){if(m.e[j].g==2){r.push_back({pl[pi].at(best),pl[pi].D});pi++;}else{auto&c=co[j];r.push_back({c.A*b+c.L*C[(size_t)q*256+best]+c.G*Y[best],c.D});}}bcommit(best,r);return best;
 }
};
int main(int argc,char**argv){auto start=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};BDec d(argv[1],argv[2]);double init=sec();int pre=stoi(argv[4]),gen=stoi(argv[5]);ifstream f(argv[3],ios::binary);for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);d.observe(y);}double pref=sec()-init;vector<uint8_t>v;for(int i=0;i<gen;i++)v.push_back(d.step());double g=sec()-init-pref;ofstream out(argv[6],ios::binary);out.write((char*)v.data(),v.size());out.close();struct rusage r;getrusage(RUSAGE_SELF,&r);size_t postbits=0,intervalbytes=0,states=0,prom=0;for(size_t q=0;q<d.W.size();q++){for(auto&z:d.W[q])postbits+=mpz_sizeinbase(z.get_mpz_t(),2);for(auto&z:d.snap[q])postbits+=mpz_sizeinbase(z.get_mpz_t(),2);intervalbytes+=d.IW[q].size()*sizeof(I);states+=d.bounded[q];prom+=d.promoted[q];}
 cout<<setprecision(15)<<R"({"init_sec":)"<<init<<R"(,"prefill_sec":)"<<pref<<R"(,"gen_sec":)"<<g<<R"(,"complete_sec":)"<<sec()<<R"(,"bytes_per_sec":)"<<gen/g<<R"(,"generated_bytes":)"<<gen<<R"(,"rss_kib":)"<<r.ru_maxrss<<R"(,"candidate_cells":)"<<d.candidate_cells<<R"(,"exact_max_bits":)"<<d.maxbits<<R"(,"exact_snapshot_bits":)"<<postbits<<R"(,"bounded_states":)"<<states<<R"(,"promoted_states":)"<<prom<<R"(,"interval_active_bytes":)"<<intervalbytes<<R"(,"pending_factor_bits":)"<<d.log_factor_bits<<R"(,"pending_factor_count":)"<<d.logs_count<<R"(,"peak_factor_count":)"<<d.logs_peak<<R"(,"fixed_steps":)"<<d.fixed_steps<<R"(,"small_exact_steps":)"<<d.small_steps<<R"(,"promoted_exact_steps":)"<<d.promote_steps<<R"(,"ambiguities":)"<<d.ambiguity<<"}"<<endl;
}
