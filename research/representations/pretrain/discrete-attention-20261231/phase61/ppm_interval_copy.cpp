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
int main(int argc,char**argv){
 try{
 if(argc!=6&&argc!=8)throw std::domain_error("raw PPMdepth PPMcap mode seconds [K a/b encoded separately]");
 auto t=Clock::now();Index D(read(argv[1]));U depth=std::stoull(argv[2]),cap=std::stoull(argv[3]),n=D.raw.size();std::string mode=argv[4];double sec=std::stod(argv[5]);
 if(depth>UINT32_MAX||n>UINT32_MAX)throw std::domain_error("PPM ABI");PPM P(cap,depth);D.inv.resize(n);R base=one();
 for(U i=0;i<n;i++){if((i&16383)==0&&elapsed(t)>sec)throw std::runtime_error("deadline");D.inv[i]=P.inverse(P.path(D.raw,i,false),uint8_t(D.raw[i]));base=times(base,D.inv[i]);P.observe(D.raw,i);}
 report("base_inverse",0,1,0,base,elapsed(t));
 std::cout<<"{\"kind\":\"ppm_state\",\"depth\":"<<depth<<",\"capacity_bytes\":"<<P.r.size()*sizeof(PRec)<<",\"used_bytes\":"<<U(P.used)*sizeof(PRec)<<",\"dropped\":"<<P.dropped<<"}"<<std::endl;
 if(mode=="base")return 0;
 // Frozen mode argv[6]=K, argv[7]= literal:copy ticks.
 if(mode=="frozen"){
  if(argc!=8)throw std::domain_error("frozen args");U K=std::min<U>(std::stoull(argv[6]),n);std::string q=argv[7];auto p=q.find(':');if(p==std::string::npos)throw std::domain_error("gate");U a=std::stoull(q.substr(0,p)),b=std::stoull(q.substr(p+1));
  for(U k=1;k<=K;k++){if(elapsed(t)>sec)throw std::runtime_error("deadline");D.append_length();}auto v=Clock::now();report("frozen",K,a,b,D.score(K,a,b,t,sec),elapsed(v));return 0;
 }
 if(mode!="fit"||argc!=6)throw std::domain_error("mode");
 // Reuse same resource-derived progressive length menu and dyadic
 // coarse bracketing. Actual previous index cost governs preparation stop.
 std::vector<U>Ks;double one_cost=0;
 U freeCap=std::numeric_limits<U>::max();
 for(U k=1;k<=n;k++){
  auto v=Clock::now();U z=D.append_length();double c=elapsed(v);if(k==1)one_cost=c;
  if(!(k&(k-1)))Ks.push_back(k);
  std::cout<<"{\"kind\":\"index\",\"K\":"<<k<<",\"nonzero\":"<<z<<",\"seconds\":"<<c<<"}"<<std::endl;
  if(!z||elapsed(t)+std::max(c,one_cost)*2*k>sec)break;
 }
 if(Ks.empty()||Ks.back()!=D.M.size())Ks.push_back(D.M.size());
 U G=1;while(G<=n/2)G*=2;std::vector<U>ex;
 for(U d=2;d<=G;d*=2){ex.push_back(d);if(d>UINT64_MAX/2)break;}
 std::vector<U>order;if(!ex.empty()){order.push_back(ex.front());if(ex.size()>1)order.push_back(ex.back());std::vector<std::pair<size_t,size_t>>Q{{0,ex.size()-1}};for(size_t i=0;i<Q.size();i++){auto[l,h]=Q[i];if(h<=l+1)continue;size_t m=l+(h-l)/2;order.push_back(ex[m]);Q.push_back({l,m});Q.push_back({m,h});}}
 for(U d:order)for(U k:Ks){if(elapsed(t)>sec)break;auto v=Clock::now();try{auto z=D.score(k,d-1,1,t,sec);report("score",k,d-1,1,z,elapsed(v));}catch(const std::runtime_error&e){if(std::string(e.what())=="deadline")break;throw;}}
 std::cout<<"{\"kind\":\"final\",\"seconds\":"<<elapsed(t)<<",\"K_indexed\":"<<D.M.size()<<",\"named_index_bytes\":"<<D.M.size()*n*4<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
