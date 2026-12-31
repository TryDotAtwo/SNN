// Exact CMG1 factor streaming. Supports canonical ref + unary reverse ABI.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <gmpxx.h>
using Z=mpz_class;using U=uint32_t;using L=uint64_t;
static void need(bool x,const char*m){if(!x)throw std::runtime_error(m);}
static Z gcd(const Z&a,const Z&b){Z z;mpz_gcd(z.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return z;}
static Z lcm(const Z&a,const Z&b){Z z;mpz_lcm(z.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());return z;}
static size_t bits(const Z&a){return a==0?0:mpz_sizeinbase(a.get_mpz_t(),2);}
static Z divx(const Z&a,U b){need(b&&mpz_divisible_ui_p(a.get_mpz_t(),b),"exact length divide");Z z;mpz_divexact_ui(z.get_mpz_t(),a.get_mpz_t(),b);return z;}
struct Rat{Z n=0,d=1;};
static Rat reduced(Z n,Z d){need(d>0&&n>=0,"ratio");Z g=gcd(n,d);return{n/g,d/g};}
struct Rec{U a=0,b=0,c=0;};static_assert(sizeof(Rec)==12);
struct BaseLaw{Z D=1;std::array<Z,256>N;};
struct PPM{
 U slots,order;std::vector<Rec> r;L dropped=0;
 PPM(U s,U d):slots(s),order(d){need(s>2,"PPM slots");reset();}
 void reset(){r.clear();r.resize(2);dropped=0;}
 U alloc(Rec a){if(r.size()>=slots)return 0;if(r.size()==r.capacity()){size_t c=std::min<size_t>(slots,std::max(r.size()+1,r.capacity()*2));r.reserve(c);}U i=U(r.size());r.push_back(a);return i;}
 U child(U p,U y,bool make){for(U k=r[p].a;k;k=r[k].a)if(r[k].c==y)return r[k].b;
  if(!make||r.size()+2>slots)return 0;U q=alloc({}),e=alloc({r[p].a,q,y});need(q&&e,"context allocate");r[p].a=e;return q;}
 void update(U p,U y){for(U k=r[p].b;k;k=r[k].a)if(r[k].c==y){need(r[k].b!=UINT32_MAX&&r[p].c!=UINT32_MAX,"PPM count overflow");r[k].b++;r[p].c++;return;}
  U k=alloc({r[p].b,1,y});if(k){need(r[p].c!=UINT32_MAX,"PPM total overflow");r[p].b=k;r[p].c++;}else dropped++;}
 std::vector<U>path(const std::vector<uint8_t>&raw,size_t t){std::vector<U>P{1};for(U j=1;j<=order&&j<=t;j++){U q=child(P.back(),raw[t-j],false);if(!q)break;P.push_back(q);}return P;}
 void observe(const std::vector<uint8_t>&raw,size_t t){U p=1;update(p,raw[t]);for(U j=1;j<=order&&j<=t;j++){U q=child(p,raw[t-j],true);if(!q){dropped++;break;}p=q;update(p,raw[t]);}}
 Rat scalar(const std::vector<uint8_t>&raw,U y){auto P=path(raw,raw.size());std::array<bool,256>seen{};U av=256;Z n=1,d=1;
  for(size_t j=P.size();j-->0;){U p=P[j],dd=0,c=0;L nn=0;for(U k=r[p].b;k;k=r[k].a)if(!seen[r[k].c]){nn+=r[k].b;dd++;if(r[k].c==y)c=r[k].b;}
   if(!dd)continue;Z den=Z((unsigned long)nn)+(dd<av?dd:0);if(c)return reduced(n*c,d*den);
   need(dd<av,"PPM escape");n*=dd;d*=den;for(U k=r[p].b;k;k=r[k].a)if(!seen[r[k].c]){seen[r[k].c]=true;--av;}}
  need(av&&!seen[y],"PPM final escape");return reduced(n,d*av);}
 BaseLaw law(const std::vector<uint8_t>&raw){auto P=path(raw,raw.size());std::array<bool,256>seen{};U av=256;
  struct Lev{Z den;U d;std::vector<std::pair<U,U>>v;};std::vector<Lev>L0;
  for(size_t j=P.size();j-->0&&av;){U p=P[j],d=0;L n=0;std::vector<std::pair<U,U>>v;
   for(U k=r[p].b;k;k=r[k].a)if(!seen[r[k].c]){n+=r[k].b;d++;v.push_back({r[k].c,r[k].b});}
   if(!d)continue;Z den=Z((unsigned long)n)+(d<av?d:0);for(auto [y,c]:v){seen[y]=true;av--;}
   L0.push_back({den,d,std::move(v)});}
  BaseLaw B;B.D=av?av:1;for(auto&x:L0)B.D*=x.den;Z rem=B.D,pre=1;
  for(auto&x:L0){rem/=x.den;for(auto[y,c]:x.v)B.N[y]=pre*c*rem;pre*=x.d;}
  for(U y=0;y<256;y++)if(!seen[y])B.N[y]=pre;
  Z check=0;for(auto&n:B.N){need(n>0,"positive base");check+=n;}need(check==B.D,"base mass");return B;
 }
};
struct Reader{const uint8_t*p;size_t n,i=0;Reader(const uint8_t*x,size_t z):p(x),n(z){}U byte(){need(i<n,"truncated cp");return p[i++];}
 U u32(){U z=0;for(int j=0;j<4;j++)z|=byte()<<(8*j);return z;}
 U uv(){L z=0;unsigned k=0,count=0;while(true){U a=byte();++count;need(k<35,"varint range");z|=L(a&127)<<k;if(a<128){need(z<=UINT32_MAX&&(count==1||a),"canonical varint");return U(z);}k+=7;}}
 void tag(const char*s){for(;*s;s++)need(byte()==U(uint8_t(*s)),"cp tag");}
 std::string take(U n0){need(n0<=n-i,"cp bytes");std::string s((const char*)p+i,n0);i+=n0;return s;}
};
struct Op{U v;bool rev,first;};
struct Model{
 U order,slots,M=1,g=0,K=0;std::string suffix;std::vector<Op>ops;std::vector<std::vector<bool>>after;
 Model(const uint8_t*x,size_t n){Reader r(x,n);r.tag("PPM1");order=r.byte();slots=r.u32();need(slots>2,"PPM slots");
  if(r.i==r.n)return;r.tag("CMG1");g=r.byte();M=r.uv();need(g>0&&M>0,"macro gate/M");suffix=r.take(r.uv());U m=r.uv();need(m&&m<=r.n-r.i,"ops count");bool reuse=false;
  for(U i=0;i<m;i++){U t=r.byte(),v=r.uv();if(t==1){need(v<=K,"binding order");bool first=v==K;if(first)K++;else reuse=true;ops.push_back({v,false,first});}
   else{need(t==2&&v==0&&r.uv()==1,"native unary reverse ABI");U a=r.uv();need(a<K,"unbound reverse");ops.push_back({a,true,false});reuse=true;}}
  need(r.i==r.n&&reuse&&ops[0].first,"macro canonical");after.resize(m);std::vector<bool>live(K);
  for(size_t i=m;i-->0;){after[i]=live;if(ops[i].first)live[ops[i].v]=false;else live[ops[i].v]=true;}
 }
};
struct Key{U i=0,k=0;std::vector<std::string>b;bool operator==(const Key&o)const{return i==o.i&&k==o.k&&b==o.b;}};
struct KH{size_t operator()(const Key&k)const{size_t z=k.i*1315423911u+k.k;for(auto&s:k.b)z^=std::hash<std::string>{}(s)+0x9e3779b9+(z<<6)+(z>>2);return z;}};
using Table=std::unordered_map<Key,Z,KH>;
struct Stat{L transitions=0,merges=0,affine=0,candidates=0,steps=0;size_t peak_states=0,peak_launch=0,peak_local_bits=0,peak_den_bits=0,peak_global_bits=0,peak_key_bytes=0,peak_coeff_payload=0;};
struct Local{
 Table W;Z D=1;Local(const Model&m){W.emplace(Key{0,0,std::vector<std::string>(m.K)},Z(1));D=m.M;}
 static void add(Table&T,Key k,const Z&w,Stat&s,size_t cap){if(w==0)return;auto[it,new0]=T.try_emplace(std::move(k),w);if(!new0){it->second+=w;s.merges++;}if(cap&&T.size()>cap)throw std::runtime_error("state cap");}
 static void ready(const Model&m,Table&T,Z&arr,U i,std::vector<std::string>b,const Z&w,Stat&s,size_t cap){
  if(i==m.ops.size()){arr+=w;return;}
  Z z=m.ops[i].first?divx(w,m.M):w;add(T,Key{i,0,std::move(b)},z,s,cap);
 }
 static U emitbyte(const Model&m,const Key&k){auto&o=m.ops[k.i];auto&z=k.b[o.v];need(k.k<z.size(),"certain span");return (uint8_t)z[o.rev?z.size()-1-k.k:k.k];}
 void affine(const Model&m,Z&A,std::array<Z,256>&C)const{
  for(auto&[k,w]:W){auto&o=m.ops[k.i];if(o.first)A+=w*(m.M-k.k);else C[emitbyte(m,k)]+=w;}
 }
 Rat consume(const Model&m,const std::vector<uint8_t>&raw,const Rat&B,Stat&s,size_t cap){
  const U y=raw.back();Table Q;Z arr=0;bool certain=false;for(auto&[k,w]:W)if(!m.ops[k.i].first){certain=true;break;}
  Z p=certain?B.n:Z(1),q=certain?B.d:Z(1);Z a=p*m.M,b=q*m.M;need(p>0,"positive B");D*=a;
  for(auto&[k,w]:W){s.transitions++;auto&o=m.ops[k.i];
   if(o.first){U age=k.k+1;need(age<=m.M,"random age");Z z=w*a;
    if(age<m.M){Key u=k;u.k=age;add(Q,std::move(u),z,s,cap);}
    auto v=k.b;if(m.after[k.i][o.v]){need(age<=raw.size(),"binding length");v[o.v]=std::string((const char*)raw.data()+raw.size()-age,age);}
    for(U j=0;j<m.K;j++)if(!m.after[k.i][j])v[j].clear();ready(m,Q,arr,k.i+1,std::move(v),z,s,cap);
   }else if(emitbyte(m,k)==y){Z z=w*b;U len=U(k.b[o.v].size());if(k.k+1<len){Key u=k;u.k++;add(Q,std::move(u),z,s,cap);}
    else{auto v=k.b;for(U j=0;j<m.K;j++)if(!m.after[k.i][j])v[j].clear();ready(m,Q,arr,k.i+1,std::move(v),z,s,cap);}}
  }
  Z g=gcd(D,arr);for(auto&[k,w]:Q){if(g==1)break;g=gcd(g,w);}if(g!=1){D/=g;arr/=g;for(auto&[k,w]:Q)w/=g;}
  W=std::move(Q);return reduced(arr,D);
 }
};
struct Launch{Z w;Local l;Launch(const Z&z,const Model&m):w(z),l(m){}};
struct Aff{Z A=0,Z0=0;std::array<Z,256>C;};
struct Dec{
 Model m;PPM base;std::vector<uint8_t>raw;std::vector<Launch>L0;Z N=1;size_t cap;Stat s;
 std::unique_ptr<Aff> cache;std::unique_ptr<BaseLaw>Bcache;
 Dec(const uint8_t*x,size_t n,size_t c):m(x,n),base(m.slots,m.order),cap(c){}
 void reset(){base.reset();raw.clear();L0.clear();N=1;s=Stat();cache.reset();Bcache.reset();}
 BaseLaw& law(){if(!Bcache)Bcache=std::make_unique<BaseLaw>(base.law(raw));return *Bcache;}
 Rat scalar(U y){if(Bcache)return reduced(Bcache->N[y],Bcache->D);return base.scalar(raw,y);}
 Aff& aff(){if(cache)return *cache;s.affine++;auto A=std::make_unique<Aff>();Z den=1;for(auto&l:L0)den=lcm(den,l.l.D);
  A->A=N*den;for(auto&l:L0){Z a=0;std::array<Z,256>c;l.l.affine(m,a,c);Z z=l.w*(den/l.l.D);A->A+=z*a;for(U y=0;y<256;y++)if(c[y])A->C[y]+=z*c[y];}
  A->Z0=A->A;for(auto&x:A->C)A->Z0+=x;need(A->Z0>0,"posterior");cache=std::move(A);return *cache;}
 Rat prob(U y){auto&a=aff();auto b=scalar(y);return reduced(a.A*b.n+a.C[y]*b.d,a.Z0*b.d);}
 U greedy(){auto&a=aff();auto&b=law();U bestbase=0;for(U y=1;y<256;y++)if(b.N[y]>b.N[bestbase])bestbase=y;
  U best=bestbase;Z v=a.A*b.N[best]+a.C[best]*b.D;s.candidates++;
  for(U y=0;y<256;y++)if(a.C[y]&&y!=bestbase){s.candidates++;Z z=a.A*b.N[y]+a.C[y]*b.D;if(z>v||(z==v&&y<best)){best=y;v=std::move(z);}}
  return best;}
 bool gate()const{return m.g&&raw.size()>=m.suffix.size()&&(!m.suffix.size()||std::memcmp(raw.data()+raw.size()-m.suffix.size(),m.suffix.data(),m.suffix.size())==0);}
 void metrics(){size_t states=0,key=0,co=bits(N);s.peak_global_bits=std::max(s.peak_global_bits,bits(N));
  for(auto&x:L0){states+=x.l.W.size();s.peak_global_bits=std::max(s.peak_global_bits,bits(x.w));s.peak_den_bits=std::max(s.peak_den_bits,bits(x.l.D));co+=bits(x.w)+bits(x.l.D);
   for(auto&[k,w]:x.l.W){size_t z=bits(w);co+=z;s.peak_local_bits=std::max(s.peak_local_bits,z);for(auto&v:k.b)key+=v.size();}}
  s.peak_states=std::max(s.peak_states,states);s.peak_launch=std::max(s.peak_launch,L0.size());s.peak_key_bytes=std::max(s.peak_key_bytes,key);s.peak_coeff_payload=std::max(s.peak_coeff_payload,(co+7)/8);
 }
 void consume(U y){need(y<256,"byte");Rat B=scalar(y);bool g=gate();Z ordinary=N;
  if(g){ordinary*=256-m.g;for(auto&x:L0)x.w*=256;L0.emplace_back(N*m.g,m);}
  raw.push_back(uint8_t(y));std::vector<Rat>A;Z L=1;size_t tot=0;
  for(auto&x:L0){A.push_back(x.l.consume(m,raw,B,s,cap));if(A.back().n)L=lcm(L,A.back().d);tot+=x.l.W.size();if(cap&&tot>cap)throw std::runtime_error("total state cap");}
  Z next=ordinary*L;std::vector<Launch>live;live.reserve(L0.size());
  for(size_t i=0;i<L0.size();i++){auto&x=L0[i];auto&r=A[i];if(r.n)next+=x.w*r.n*(L/r.d);if(!x.l.W.empty()){x.w*=L;live.push_back(std::move(x));}}
  Z d=next;for(auto&x:live){if(d==1)break;d=gcd(d,x.w);}need(d>0,"boundary");if(d!=1){next/=d;for(auto&x:live)x.w/=d;}
  N=std::move(next);L0=std::move(live);base.observe(raw,raw.size()-1);cache.reset();Bcache.reset();s.steps++;metrics();
 }
 std::string vector(){auto&a=aff();auto&b=law();std::ostringstream o;o<<a.Z0*b.D;for(U y=0;y<256;y++)o<<" "<<a.A*b.N[y]+a.C[y]*b.D;return o.str();}
 std::string stats()const{std::ostringstream o;o<<"{\"bytes\":"<<raw.size()<<",\"ppm_used\":"<<base.r.size()<<",\"ppm_capacity_bytes\":"<<base.r.capacity()*12<<",\"ppm_slots\":"<<base.slots<<",\"ppm_dropped\":"<<base.dropped
 <<",\"raw_capacity\":"<<raw.capacity()<<",\"peak_launches\":"<<s.peak_launch<<",\"peak_local_states\":"<<s.peak_states
 <<",\"peak_local_bits\":"<<s.peak_local_bits<<",\"peak_local_den_bits\":"<<s.peak_den_bits<<",\"peak_global_bits\":"<<s.peak_global_bits
 <<",\"peak_key_bytes\":"<<s.peak_key_bytes<<",\"peak_coeff_payload_lower\":"<<s.peak_coeff_payload
 <<",\"local_transitions\":"<<s.transitions<<",\"merges\":"<<s.merges<<",\"affine_calls\":"<<s.affine<<",\"candidate_cells\":"<<s.candidates<<"}";return o.str();}
};
static char* copystr(const std::string&s){auto p=(char*)std::malloc(s.size()+1);if(!p)return nullptr;std::memcpy(p,s.c_str(),s.size()+1);return p;}
extern "C" {
void* cmg_new(const uint8_t*p,size_t n,size_t cap){try{return new Dec(p,n,cap);}catch(...){return nullptr;}}
void cmg_free(void*p){delete (Dec*)p;}
void cmg_stringfree(char*p){std::free(p);}
int cmg_reset(void*p){try{((Dec*)p)->reset();return 1;}catch(...){return 0;}}
char* cmg_prob(void*p,U y){try{auto q=((Dec*)p)->prob(y);return copystr(q.n.get_str()+" "+q.d.get_str());}catch(...){return nullptr;}}
char* cmg_vec(void*p){try{return copystr(((Dec*)p)->vector());}catch(...){return nullptr;}}
int cmg_greedy(void*p){try{return ((Dec*)p)->greedy();}catch(...){return -1;}}
int cmg_consume(void*p,U y){try{((Dec*)p)->consume(y);return 1;}catch(...){return 0;}}
char* cmg_stats(void*p){try{return copystr(((Dec*)p)->stats());}catch(...){return nullptr;}}
}

