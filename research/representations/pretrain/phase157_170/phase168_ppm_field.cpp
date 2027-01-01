// Strong matched-history adaptive PPM-C base, same proper CIC prefix
// marginal and directed native interval score as static context model.
#define main cic_reference_main
#include "causal_interval_copy.cpp"
#undef main
#include <sys/resource.h>
struct PRec{uint32_t edge,count,total;};
struct PPM{
 std::vector<PRec>r;uint32_t used=2;uint32_t D;U dropped=0;
 PPM(U bytes,uint32_t depth):r(bytes/sizeof(PRec)),D(depth){if(r.size()<=2||r.size()>std::numeric_limits<uint32_t>::max())throw std::domain_error("PPM cap");}
 uint32_t alloc(PRec v){if(used>=r.size())return 0;r[used]=v;return used++;}
 uint32_t child(uint32_t p,int y,bool make){
  for(auto k=r[p].edge;k;k=r[k].edge)if(r[k].total==U(y))return r[k].count;
  if(!make||U(used)+2>r.size())return 0;auto c=alloc({0,0,0}),k=alloc({r[p].edge,c,U(y)});r[p].edge=k;return c;
 }
 void update(uint32_t p,int y){
  for(auto k=r[p].count;k;k=r[k].edge)if(r[k].total==U(y)){if(r[k].count==UINT32_MAX||r[p].total==UINT32_MAX)throw std::overflow_error("PPM count");r[k].count++;r[p].total++;return;}
  auto k=alloc({r[p].count,1,U(y)});if(k){r[p].count=k;r[p].total++;}else dropped++;
 }
 std::vector<uint32_t>path(const std::string&v,U t,bool make){
  std::vector<uint32_t>p{1};for(U j=1;j<=D&&j<=t;j++){auto k=child(p.back(),uint8_t(v[t-j]),make);if(!k)break;p.push_back(k);}return p;
 }
 R inverse(const std::vector<uint32_t>&p,int y){
  std::array<bool,256>excluded{};int available=256;R x=one();
  for(I i=I(p.size())-1;i>=0;i--){
   U n=0,d=0,c=0;for(auto k=r[p[i]].count;k;k=r[k].edge)if(!excluded[r[k].total]){n+=r[k].count;d++;if(r[k].total==U(y))c=r[k].count;}
   if(!d)continue;if(c)return rat(x,n+(d==U(available)?0:d),c);
   if(d>=U(available))throw std::domain_error("PPM escape");x=rat(x,n+d,d);
   for(auto k=r[p[i]].count;k;k=r[k].edge)if(!excluded[r[k].total]){excluded[r[k].total]=true;available--;}
  }
  if(!available||excluded[y])throw std::domain_error("PPM fallback");return rat(x,available,1);
 }
 void observe(const std::string&v,U t){
  uint32_t p=1;update(p,uint8_t(v[t]));for(U j=1;j<=D&&j<=t;j++){auto k=child(p,uint8_t(v[t-j]),true);if(!k){dropped++;break;}p=k;update(p,uint8_t(v[t]));}
 }
};
static void report(const char*kind,U K,U a,U b,R z,double sec){
 std::cout<<"{\"kind\":\""<<kind<<"\",\"K\":"<<K<<",\"a\":"<<a<<",\"b\":"<<b<<",\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e<<",\"seconds\":"<<sec<<"}"<<std::endl;
}
int main(int argc,char**argv){try{
 if(argc!=5)throw std::domain_error("raw lengths depth cap");
 std::string raw=read(argv[1]);std::ifstream f(argv[2]);if(!f)throw std::runtime_error("length file");
 U D=std::stoull(argv[3]),cap=std::stoull(argv[4]),pos=0,n=0;PPM P(cap,D);U L;
 while(f>>L){if(L>raw.size()-pos)throw std::domain_error("field extent");R v=one();for(U i=0;i<L;i++){v=times(v,P.inverse(P.path(raw,pos,false),uint8_t(raw[pos])));P.observe(raw,pos++);}report("field",n++,L,0,v,0);}
 if(pos!=raw.size())throw std::domain_error("full extent");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
