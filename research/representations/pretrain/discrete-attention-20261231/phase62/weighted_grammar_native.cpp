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
int main(int argc,char**argv){try{
 if(argc<6)throw std::domain_error("raw depth cap seconds table...");
 auto t=Clock::now();auto raw=read(argv[1]);U depth=std::stoull(argv[2]),cap=std::stoull(argv[3]);double sec=std::stod(argv[4]);
 PPMOrig P(cap,depth);std::vector<R>inv;inv.reserve(raw.size());R base=one();
 for(U i=0;i<raw.size();i++){if((i&4095)==0&&elapsed(t)>sec)throw std::runtime_error("base deadline");auto q=P.inverse(P.path(raw,i,false),uint8_t(raw[i]));inv.push_back(q);base=times(base,q);P.observe(raw,i);}
 report("base_inverse",0,1,0,base,elapsed(t));std::cout<<"{\"used_bytes\":"<<U(P.used)*sizeof(PRec)<<",\"dropped\":"<<P.dropped<<"}"<<std::endl;
 for(int j=5;j<argc;j++){if(elapsed(t)>sec)break;auto s=Clock::now();try{Table T(read(argv[j]));auto z=T.score(raw,inv,t,sec);report(argv[j],T.K,T.a,T.b,z,elapsed(s));}catch(const std::runtime_error&e){if(std::string(e.what())=="deadline")break;throw;}}
 std::cout<<"{\"total_seconds\":"<<elapsed(t)<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}return 0;
}
