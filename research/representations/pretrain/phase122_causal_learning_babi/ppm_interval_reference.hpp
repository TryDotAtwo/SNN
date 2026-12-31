// Exact root PPM arena reference from ppm_interval_copy.cpp; lazy physical allocation variant preserves logical cap.
struct PRec{uint32_t edge,count,total;};
struct PPMOrig{
 std::vector<PRec>r;uint32_t used=2;uint32_t D;U dropped=0;
 PPMOrig(U bytes,uint32_t depth):r(bytes/sizeof(PRec)),D(depth){if(r.size()<=2||r.size()>std::numeric_limits<uint32_t>::max())throw std::domain_error("PPM cap");}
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

struct LazyPPM{
 std::vector<PRec>r;uint32_t used=2;uint32_t D;U dropped=0;U limit;
 LazyPPM(U bytes,uint32_t depth):r(2),D(depth),limit(bytes/sizeof(PRec)){if(limit<=2||limit>std::numeric_limits<uint32_t>::max())throw std::domain_error("PPM cap");}
 uint32_t alloc(PRec v){if(used>=limit)return 0;if(r.capacity()<U(used)+1)r.reserve(std::min<U>(limit,std::max<U>(U(used)+1,2*U(r.capacity()))));r.push_back(v);return used++;}
 uint32_t child(uint32_t p,int y,bool make){
  for(auto k=r[p].edge;k;k=r[k].edge)if(r[k].total==U(y))return r[k].count;
  if(!make||U(used)+2>limit)return 0;auto c=alloc({0,0,0}),k=alloc({r[p].edge,c,U(y)});r[p].edge=k;return c;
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

