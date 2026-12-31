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
struct Model{vector<uint8_t>base;vector<Expert>e;int round_D=0;Model(string cp){Reader r(cp);string framing=r.tag();if(framing=="TAP1"){size_t n=r.u(4);auto b=r.take(n);r=Reader(move(b));framing=r.tag();}if(framing=="UAP1")framing=r.tag();assert(framing=="IAC1");base=r.take(r.u(4));string tag=r.tag();assert(tag=="APX1"||tag=="AEX1"||tag=="APQ1");if(tag=="APQ1")round_D=r.u(2);int n=r.u(2),tot=0,p=0;for(int j=0;j<n;j++){int a=(int16_t)r.u(2),g=r.u(1),b=0;uint32_t slots=0;assert(g>=0&&g<=2);if(g==1)b=(int16_t)r.u(2);if(g==2)slots=r.u(4);int k=r.u(2);assert(k>0);tot+=k;e.push_back({a,g,b,k,g==2?p++:-1,slots});}assert(tot==256&&r.p==r.d.size());}};
struct Rat{Z n,d;};
Z lcmz(const Z&a,const Z&b){Z z;mpz_lcm(z.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return z;}
struct SparseLaw{Z D,uniform;array<Z,256>n;array<bool,256>seen{}; const Z&at(int y)const{return seen[y]?n[y]:uniform;}};
SparseLaw ppm_law_reference(ppm_native::PPM&m,const vector<uint8_t>&v){auto P=m.path(v,v.size(),false);array<bool,256>seen{};vector<pair<int,Q>>out;int av=256;Q R=1;for(int i=(int)P.size()-1;i>=0&&av;i--){auto p=P[i];uint32_t n=0,d=0;vector<pair<int,uint32_t>>z;
  for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){n+=m.r[k].b;d++;z.push_back({m.r[k].c,m.r[k].b});}
  if(!d)continue;uint32_t den=n+(d==av?0:d);for(auto[y,c]:z){Q a=R*frac(c,den);out.push_back({y,move(a)});seen[y]=true;av--;}
  if(av)R*=frac(d,den);
 }
 Q uniform=av?R/av:Q(0);Z D=uniform.get_den();for(auto&[y,p]:out)D=lcmz(D,p.get_den());SparseLaw l;l.D=D;l.uniform=uniform.get_num()*(D/uniform.get_den());Z check=l.uniform*av;
 for(auto&[y,p]:out){l.seen[y]=true;l.n[y]=p.get_num()*(D/p.get_den());check+=l.n[y];}assert(check==D);return l;
}

using V128=__uint128_t;
Z z128(V128 x){U p[2]={(U)x,(U)(x>>64)};Z z;mpz_import(z.get_mpz_t(),2,-1,8,0,0,p);return z;}
struct PLevel{uint32_t D,d;vector<pair<int,uint32_t>>v;};
SparseLaw ppm_law(ppm_native::PPM&m,const vector<uint8_t>&v){
 auto P=m.path(v,v.size(),false);array<bool,256>seen{};vector<PLevel>L;int av=256;
 for(int i=(int)P.size()-1;i>=0&&av;i--){auto p=P[i];uint32_t n=0,d=0;vector<pair<int,uint32_t>>z;
  for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){n+=m.r[k].b;d++;z.push_back({m.r[k].c,m.r[k].b});}
  if(!d)continue;uint32_t den=n+(d==av?0:d);for(auto[y,c]:z){seen[y]=true;av--;}
  L.push_back({den,d,move(z)});
 }
 // Canonical common denominator from actual active escape levels, no
 // pairwise lcm per emitted symbol. Exact fixed128 if checked product fits;
 // arbitrary GMP fallback if physical product width exceeds 128.
 V128 D=av?av:1;bool ok=true;for(auto&l:L){if(D>(~V128(0))/l.D){ok=false;break;}D*=l.D;}
 SparseLaw out;out.seen=seen;
 if(ok){V128 rem=D,pre=1;for(auto&l:L){assert(rem%l.D==0);rem/=l.D;for(auto[y,c]:l.v)out.n[y]=z128(pre*c*rem);pre*=l.d;}
  out.D=z128(D);out.uniform=av?z128(pre):Z(0);
 }else{Z DD=av?av:1;for(auto&l:L)DD*=l.D;Z rem=DD,pre=1;for(auto&l:L){assert(mpz_divisible_ui_p(rem.get_mpz_t(),l.D));rem/=l.D;for(auto[y,c]:l.v)out.n[y]=pre*c*rem;pre*=l.d;}out.D=DD;out.uniform=av?pre:Z(0);}
 Z check=out.uniform*av;for(int y=0;y<256;y++)if(seen[y])check+=out.n[y];assert(check==out.D);return out;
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
double l2z(const Z&x){long e;double f=mpz_get_d_2exp(&e,x.get_mpz_t());return log2(f)+e;}
struct QDec:Dec{
 int J,TK;size_t fixed_accept=0,fixed_fallback=0;vector<uint8_t>tickets;long double bits=0;size_t updates=0;double min_lambda=1;
 QDec(string cp,string abi):Dec(cp,abi),J(m.e.size()),TK(m.round_D),tickets((B.K+1)*J){
  assert(TK==256&&J>=2&&J<=256);for(int q=0;q<=B.K;q++)for(int j=0;j<J;j++){assert(m.e[j].k>0&&m.e[j].k<256);tickets[(size_t)q*J+j]=m.e[j].k;}
 }
 uint8_t*tk(){return tickets.data()+(size_t)q*J;}
 void exact_qcommit(int y,vector<Rat>&r,bool score=false){auto *w=tk();Z D=1;for(auto&z:r)D=lcmz(D,z.d);Z total=0;vector<Z>f(J);for(int j=0;j<J;j++){f[j]=Z(w[j])*r[j].n*(D/r[j].d);total+=f[j];assert(f[j]>0);}if(score)bits+=l2z(D)+8-l2z(total);
  // Proper quantized posterior with exact lower domination on every active
  // expert, and max-min distribution of remaining ticket slack.
  int base=TK-J+1,sum=0;vector<int>z(J);for(int j=0;j<J;j++){Z n=f[j]*base,qq;mpz_cdiv_q(qq.get_mpz_t(),n.get_mpz_t(),total.get_mpz_t());z[j]=qq.get_ui();assert(z[j]>0);sum+=z[j];}assert(sum<=TK);
  while(sum<TK){int best=0;for(int j=1;j<J;j++)if(Z(z[j])*f[best]<Z(z[best])*f[j])best=j;z[best]++;sum++;}
  // Every ticket is true 8-bit when J≥2 (all positive).
  for(int j=0;j<J;j++){assert(z[j]>0&&z[j]<256);assert(Z(z[j])*total>=Z(base)*f[j]);w[j]=z[j];}
  updates++;advance(y);
 }

 // Exact same APQ ticket law; use a checked fixed-width interval fast path.
 // All masses <= TK and their sum <= TK; choose precision from the widest
 // available portable integer lane and one guard bit, not observed examples.
 bool fixed_project(const uint8_t*w,const vector<Rat>&r,vector<int>&z){
  int prec=numeric_limits<U>::digits-1-std::bit_width((unsigned)TK-1);
  U slo=0,shi=0;vector<U>lo(J),hi(J);
  for(int j=0;j<J;j++){
   assert(r[j].n>0&&r[j].n<=r[j].d);
   Z n=(Z(w[j])*r[j].n)<<prec,qv,rem;
   mpz_fdiv_qr(qv.get_mpz_t(),rem.get_mpz_t(),n.get_mpz_t(),r[j].d.get_mpz_t());
   assert(mpz_fits_ulong_p(qv.get_mpz_t()));
   lo[j]=qv.get_ui();hi[j]=lo[j]+(rem!=0);
   slo+=lo[j];shi+=hi[j];
  }
  if(!slo)return false;
  auto ceildiv=[](V128 a,U b){return (a+b-1)/b;};
  int base=TK-J+1,sum=0;
  z.resize(J);
  for(int j=0;j<J;j++){
   auto a=ceildiv(V128(base)*lo[j],shi);
   auto b=ceildiv(V128(base)*hi[j],slo);
   if(a!=b||!a||a>=256)return false;
   z[j]=int(a);sum+=z[j];
  }
  if(sum>TK)return false;
  while(sum<TK){
   int best=0;
   for(int j=1;j<J;j++){
    // Original strict comparison z[j]*f[best] < z[best]*f[j].
    auto a0=V128(z[j])*lo[best],a1=V128(z[j])*hi[best];
    auto b0=V128(z[best])*lo[j],b1=V128(z[best])*hi[j];
    if(a1<b0)best=j;
    else if(a0>=b1){} // includes certified exact tie; retain earlier
    else return false;
   }
   z[best]++;sum++;
  }
  return true;
 }
 void qcommit(int y,vector<Rat>&r,bool score=false){
  vector<int> z;
  if(!score&&fixed_project(tk(),r,z)){
   auto *w=tk();for(int j=0;j<J;j++){assert(z[j]>0&&z[j]<256);w[j]=z[j];}
   fixed_accept++;updates++;advance(y);
  }else{fixed_fallback++;exact_qcommit(y,r,score);}
 }
 void observe(int y,bool score=false){U b=B.num(q,y);vector<Rat>r;for(auto&e:m.e){if(e.g==2)r.push_back(ppm_scalar(*P[e.ppm],raw,y));else{auto c=coeff(e);r.push_back({c.A*b+c.L*C[(size_t)q*256+y]+c.G*Y[y],c.D});}}qcommit(y,r,score);}
 int step(){auto *w=tk();vector<Co>co;vector<SparseLaw>pl;vector<Z>D;for(auto&e:m.e){if(e.g==2){pl.push_back(ppm_law(*P[e.ppm],raw));co.push_back({0,0,0,pl.back().D});D.push_back(pl.back().D);}else{co.push_back(coeff(e));D.push_back(co.back().D);}}
  Z den=1;for(auto&d:D)den=lcmz(den,d);Z A=0,L=0,G=0;vector<Z>pc;for(int j=0;j<J;j++){Z c=Z(w[j])*(den/D[j]);if(m.e[j].g==2)pc.push_back(move(c));else{A+=c*co[j].A;L+=c*co[j].L;G+=c*co[j].G;}}
  array<bool,256>S{};for(int y=0;y<256;y++){if((L!=0&&C[(size_t)q*256+y])||(G!=0&&Y[y]))S[y]=true;for(auto&l:pl)if(l.seen[y])S[y]=true;}
  if(A!=0){auto o=B.rank(q);for(int j=0;j<256;j++)if(!S[o[j]]){S[o[j]]=true;break;}}else for(int y=0;y<256;y++)if(!S[y]){S[y]=true;break;}
  int best=-1;Z val=0;for(int y=0;y<256;y++)if(S[y]){candidate_cells++;Z v=A*B.num(q,y)+L*C[(size_t)q*256+y]+G*Y[y];for(size_t k=0;k<pl.size();k++)v+=pc[k]*pl[k].at(y);if(best<0||v>val){best=y;val=move(v);}}assert(best>=0);
  U b=B.num(q,best);vector<Rat>r;int pi=0;for(int j=0;j<J;j++){if(m.e[j].g==2){r.push_back({pl[pi].at(best),pl[pi].D});pi++;}else{auto&c=co[j];r.push_back({c.A*b+c.L*C[(size_t)q*256+best]+c.G*Y[best],c.D});}}qcommit(best,r);return best;
 }
};
int main(int argc,char**argv){auto start=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};QDec d(argv[1],argv[2]);double init=sec();ifstream f(argv[3],ios::binary);bool scoring=string(argv[4])=="score";double pref=0,gen=0;size_t n=0;if(scoring){for(int y;(y=f.get())>=0;){d.observe(y,true);n++;}gen=sec()-init;}
else{int pre=stoi(argv[4]),g=stoi(argv[5]);for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);d.observe(y);}pref=sec()-init;vector<uint8_t>v;for(int i=0;i<g;i++)v.push_back(d.step());gen=sec()-init-pref;n=v.size();ofstream out(argv[6],ios::binary);out.write((char*)v.data(),v.size());}
 struct rusage r;getrusage(RUSAGE_SELF,&r);size_t pcap=0,pused=0;for(auto&x:d.P){pcap+=x->r.size()*12;pused+=x->used*12;}
 cout<<setprecision(15)<<R"({"mode":")"<<(scoring?"score":"generate")<<R"(","init_sec":)"<<init<<R"(,"prefill_sec":)"<<pref<<R"(,"run_sec":)"<<gen<<R"(,"complete_sec":)"<<sec()<<R"(,"bytes_per_sec":)"<<n/gen<<R"(,"bytes":)"<<n<<R"(,"raw_bits":)"<<(double)d.bits<<R"(,"bpb":)"<<(scoring?(double)d.bits/n:0)<<R"(,"regret_bound_bpb":)"<<-log2((256.-d.J+1)/256.)<<R"(,"fixed_accept":)"<<d.fixed_accept<<R"(,"fixed_fallback":)"<<d.fixed_fallback<<R"(,"posterior_bytes":)"<<d.tickets.size()<<R"(,"expert_count":)"<<d.J<<R"(,"rss_kib":)"<<r.ru_maxrss<<R"(,"candidate_cells":)"<<d.candidate_cells<<R"(,"count_bytes":)"<<(d.N.size()+d.C.size()+d.Y.size())*8<<R"(,"ppm_capacity_bytes":)"<<pcap<<R"(,"ppm_used_bytes":)"<<pused<<"}"<<endl;
}
