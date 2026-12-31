// Exact outward native causal renewal evaluator of portable compiled
// weighted type grammar probabilities. PPM history is shared across arms.
#define main cic_reference_main
#include "causal_interval_copy.cpp"
#undef main
#include "ppm_interval_reference.hpp"
static void report(const char*kind,U K,U a,U b,R z,double sec){std::cout<<"{\"kind\":\""<<kind<<"\",\"K\":"<<K<<",\"a\":"<<a<<",\"b\":"<<b<<",\"lo_m\":\""<<z.lo.m<<"\",\"lo_e\":\""<<z.lo.e<<"\",\"hi_m\":\""<<z.hi.m<<"\",\"hi_e\":\""<<z.hi.e<<"\",\"seconds\":"<<sec<<"}"<<std::endl;}
struct Table{
 U C,K,a,b;std::array<uint32_t,256>type;std::array<R,256>E;
 std::vector<std::vector<R>>full,pending;
 explicit Table(const std::string &x){U p=0;auto take=[&](U n){if(n>x.size()-p)throw std::runtime_error("truncated WGT1");const char*q=x.data()+p;p+=n;return q;};auto u=[&](){return u64(take(8));};
  if(std::string(take(4),4)!="WGT1")throw std::runtime_error("table magic");
  C=u();K=u();a=u();b=u();if(C<1||C>256||!K||!a||a+b<a)throw std::domain_error("table ABI");
  auto r=[&](){R z;z.lo.m=u();z.lo.e=I(u());z.hi.m=u();z.hi.e=I(u());return z;};
  for(U i=0;i<256;i++){U j=u();if(j>=C)throw std::domain_error("type");type[i]=j;E[i]=r();if(!E[i].lo.m)throw std::domain_error("emission");}
  U n=1;for(U k=1;k<=K;k++){if(n>std::numeric_limits<U>::max()/C)throw std::overflow_error("table size");n*=C;if(n>(x.size()-p)/64)throw std::domain_error("table truncated");full.emplace_back();pending.emplace_back();full.back().resize(n);pending.back().resize(n);
   for(U j=0;j<n;j++){full.back()[j]=r();pending.back()[j]=r();}
  }if(p!=x.size())throw std::runtime_error("trailing table bytes");
 }
 R score(const std::string&raw,const std::vector<R>&inv,Clock::time_point t,double limit)const{
  const U n=raw.size(),T=a+b;std::vector<R>F(n+1);F[0]=one();R tail{};
  for(U i=0;i<n;i++){
   if((i&4095)==0&&elapsed(t)>limit)throw std::runtime_error("deadline");
   F[i+1]=plus(F[i+1],rat(F[i],a,T));R g=rat(F[i],b,T),v=one();U id=0,L=std::min(K,n-i);
   for(U l=1;l<=L;l++){
    U y=uint8_t(raw[i+l-1]);id=C*id+type[y];v=times(v,times(E[y],inv[i+l-1]));
    F[i+l]=plus(F[i+l],times(g,times(v,full[l-1][id])));
    if(i+l==n)tail=plus(tail,times(g,times(v,pending[l-1][id])));
   }
  }return plus(F[n],tail);
 }
};
static S reciprocal(S a,bool up){
 if(!a.m)throw std::domain_error("zero type mass");
 W z=W(1)<<127,q=z/a.m;if(up&&z%a.m)++q;return norm(q,-a.e-127,up);
}
static R reciprocal(R a){return {reciprocal(a.hi,false),reciprocal(a.lo,true)};}
static R type_mass(PPMOrig &P,const std::vector<uint32_t>&path,const std::array<uint32_t,256>&type,uint8_t y){
 std::array<bool,256>excluded{};int avail=256;R out{},escape=one();U target=type[y];
 for(I i=I(path.size())-1;i>=0;i--){
  U n=0,d=0,c=0;for(auto k=P.r[path[i]].count;k;k=P.r[k].edge)if(!excluded[P.r[k].total]){
   U b=P.r[k].total;n+=P.r[k].count;d++;if(type[b]==target)c+=P.r[k].count;
  }
  if(!d)continue;
  U den=n+(d==U(avail)?0:d);if(c)out=plus(out,rat(escape,c,den));
  if(d==U(avail))return out;
  escape=rat(escape,d,den);
  for(auto k=P.r[path[i]].count;k;k=P.r[k].edge)if(!excluded[P.r[k].total]){excluded[P.r[k].total]=true;avail--;}
 }
 U c=0;for(U i=0;i<256;i++)if(!excluded[i]&&type[i]==target)c++;
 if(c)out=plus(out,rat(escape,c,avail));if(!out.lo.m)throw std::domain_error("nonpositive type law");return out;
}
static R score(Index &D,const Table &G,const std::vector<R>&typeinv,U Kc,U ac,U bc,Clock::time_point t,double sec){
 U n=D.raw.size(),T=G.a+G.b,Tc=ac+bc;std::vector<R>F(n+1);F[0]=one();R tail{};
 for(U i=0;i<n;i++){
  if((i&4095)==0&&elapsed(t)>sec)throw std::runtime_error("deadline");
  R prior=rat(F[i],G.a,T),g=rat(F[i],G.b,T);
  if(!i||!bc)F[i+1]=plus(F[i+1],prior);
  else{
   F[i+1]=plus(F[i+1],rat(prior,ac,Tc));U d=intervals(i,Kc);R p=rat(prior,bc,Tc),v=one();U qmax=std::min(Kc,n-i);
   for(U l=1;l<=qmax;l++){v=times(v,D.inv[i+l-1]);U c=D.M[l-1][i];if(!c)break;F[i+l]=plus(F[i+l],times(rat(p,c,d),v));}
   U r=n-i;if(r<Kc&&r<=i){U c=0;for(U j=0;j+r<i;j++)if(!std::memcmp(D.raw.data()+j,D.raw.data()+i,r)){U L=std::min(Kc,i-j);if(L>r)c+=L-r;}if(c){R v=one();for(U k=i;k<n;k++)v=times(v,D.inv[k]);tail=plus(tail,times(rat(p,c,d),v));}}
  }
  R v=one();U id=0,L=std::min(G.K,n-i);
  for(U l=1;l<=L;l++){id=G.C*id+G.type[uint8_t(D.raw[i+l-1])];v=times(v,typeinv[i+l-1]);F[i+l]=plus(F[i+l],times(g,times(v,G.full[l-1][id])));if(i+l==n)tail=plus(tail,times(g,times(v,G.pending[l-1][id])));}
 }
 return plus(F[n],tail);
}
int main(int argc,char**argv){try{
 if(argc<9)throw std::domain_error("raw depth cap copyK copyA copyB seconds table...");
 auto t=Clock::now();Index D(read(argv[1]));U depth=std::stoull(argv[2]),cap=std::stoull(argv[3]),Kc=std::stoull(argv[4]),ac=std::stoull(argv[5]),bc=std::stoull(argv[6]);double sec=std::stod(argv[7]);U n=D.raw.size();
 if(!ac||!Kc||ac+bc<ac)throw std::domain_error("copy args");
 std::vector<Table>G;std::vector<U>route;std::vector<std::array<uint32_t,256>>types;
 for(int j=8;j<argc;j++){G.emplace_back(read(argv[j]));auto&v=G.back().type;auto p=std::find(types.begin(),types.end(),v);if(p==types.end()){route.push_back(types.size());types.push_back(v);}else route.push_back(p-types.begin());}
 std::vector<std::vector<R>>V(types.size(),std::vector<R>(n));D.inv.resize(n);PPMOrig P(cap,depth);R base=one();
 for(U i=0;i<n;i++){if((i&4095)==0&&elapsed(t)>sec)throw std::runtime_error("base deadline");uint8_t y=D.raw[i];auto path=P.path(D.raw,i,false);D.inv[i]=P.inverse(path,y);base=times(base,D.inv[i]);for(U c=0;c<types.size();c++)V[c][i]=reciprocal(type_mass(P,path,types[c],y));P.observe(D.raw,i);}
 report("base_inverse",0,1,0,base,elapsed(t));
 std::cout<<"{\"used_bytes\":"<<U(P.used)*sizeof(PRec)<<",\"dropped\":"<<P.dropped<<",\"type_partitions\":"<<types.size()<<"}"<<std::endl;
 if(bc)for(U k=1;k<=std::min(Kc,n);k++){if(elapsed(t)>sec)throw std::runtime_error("copy index deadline");D.append_length();}
 if(bc)report("copy_base",Kc,ac,bc,D.score(std::min(Kc,n),ac,bc,t,sec),elapsed(t));
 for(U j=0;j<G.size();j++){if(elapsed(t)>sec)break;auto s=Clock::now();try{auto a=score(D,G[j],V[route[j]],std::min(Kc,n),ac,bc,t,sec);report(argv[j+8],G[j].K,G[j].a,G[j].b,a,elapsed(s));}catch(const std::runtime_error&e){if(std::string(e.what())=="deadline")break;throw;}}
 std::cout<<"{\"total_seconds\":"<<elapsed(t)<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}return 0;}
