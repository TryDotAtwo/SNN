// Generic positive integer-mantissa prefix executor; CPU reference native.
// Borrowed immutable actual field descriptors. No parser, fitting or source IO.
// Ordinary JMR and role FieldLaw compile to same linear epsilon program.
#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <tuple>
#include <new>
#include <utility>
#include <chrono>
#include <cmath>
namespace np {
using U=uint64_t;using I=int64_t;using X=__uint128_t;using E=__int128_t;
constexpr uint32_t NIL=UINT32_MAX;
struct S{U m;I e;};struct R{S lo,hi;};
static_assert(sizeof(S)==16&&sizeof(R)==32,"R32 packed interval ABI");
static constexpr R zero{{0,0},{0,0}};
I ex(E e){if(e<INT64_MIN||e>INT64_MAX)throw std::overflow_error("dyadic exponent");return I(e);}
unsigned bits(X a){U h=U(a>>64),l=U(a);return h?128-__builtin_clzll(h):l?64-__builtin_clzll(l):0;}
S norm(X a,E e,bool up){
 if(!a)return {0,0};unsigned b=bits(a);
 if(b<64)return {U(a)<<(64-b),ex(e-(64-b))};
 unsigned k=b-64;X q=a>>k;
 if(up&&k&&a!=(q<<k))++q;
 if(q>>64)return {U(1)<<63,ex(e+k+1)};
 return {U(q),ex(e+k)};
}
S integer(U a){return norm(a,0,false);}
R number(U a){S x=integer(a);return {x,x};}
const R one=number(1);
int cmp(S a,S b){if(!a.m||!b.m)return (a.m>0)-(b.m>0);if(a.e!=b.e)return a.e>b.e?1:-1;return (a.m>b.m)-(a.m<b.m);}
bool valid(S a){return a.m?(a.m>>63)!=0:a.e==0;}
bool valid(R a){return valid(a.lo)&&valid(a.hi)&&cmp(a.lo,a.hi)<=0;}
S add(S a,S b,bool up){
 if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)std::swap(a,b);
 E k=E(a.e)-b.e;U q;
 if(k>=64)q=up?1:0;
 else{unsigned z=unsigned(k);q=b.m>>z;if(up&&z&&b.m!=(q<<z))++q;}
 return norm(X(a.m)+q,a.e,up);
}
S mul(S a,S b,bool up){return !a.m||!b.m?S{0,0}:norm(X(a.m)*b.m,E(a.e)+b.e,up);}
S divu(S a,U b,bool up){
 if(!b)throw std::domain_error("integer divisor");if(!a.m)return {0,0};
 X w=X(a.m)<<64,q=w/b;if(up&&w%b)++q;return norm(q,E(a.e)-64,up);
}
// Match legacy PBI1 exact operation order for integer inverse factors.
R rat(R a,U n,U d){return {divu(mul(a.lo,integer(n),false),d,false),divu(mul(a.hi,integer(n),true),d,true)};}
S quot(S a,S b,bool up){
 if(!b.m)throw std::domain_error("positive divisor unresolved");if(!a.m)return {0,0};
 X w=X(a.m)<<64,q=w/b.m;if(up&&w%b.m)++q;return norm(q,E(a.e)-b.e-64,up);
}
R plus(R a,R b){return {add(a.lo,b.lo,false),add(a.hi,b.hi,true)};}
R times(R a,R b){return {mul(a.lo,b.lo,false),mul(a.hi,b.hi,true)};}
R divide(R a,R b){return {quot(a.lo,b.hi,false),quot(a.hi,b.lo,true)};}
R prob(R a){if(cmp(a.lo,one.hi)>0)throw std::domain_error("positive probability enclosure");if(cmp(a.hi,one.hi)>0)a.hi=one.hi;return a;}
bool nz(R a){return a.hi.m!=0;}
U checked(X n){if(n>UINT64_MAX)throw std::length_error("named packet extent");return U(n);}
void need(bool ok){if(!ok)throw std::domain_error("invalid actual descriptor");}
struct Factor{U n,d;};
static_assert(sizeof(Factor)==16,"exact old inverse factor");
struct PRec{uint32_t edge,count,total;};
static_assert(sizeof(PRec)==12,"legacy PPM record ABI");
struct Journal{uint32_t i;PRec old;};
static_assert(sizeof(Journal)==16,"PPM journal ABI");

class PPM {
 public:
 std::vector<PRec> r;std::vector<uint8_t> h;
 uint32_t semantic,physical,depth,used=2;U hcap,n=0,dropped=0,scratch;
 U arcs=0,count_visits=0;
 PPM(uint32_t D,U semantic_bytes,U physical_bytes,U history_cap,U scratch_cap):
  semantic(uint32_t(semantic_bytes/12)),physical(uint32_t(physical_bytes/12)),depth(D),
  hcap(history_cap),scratch(scratch_cap){
    need(semantic_bytes/12>=3&&semantic_bytes/12<=UINT32_MAX&&physical_bytes/12>=3&&physical_bytes/12<=semantic_bytes/12);
    need(history_cap<=D);r.resize(physical);h.reserve(size_t(hcap));
 }
 uint32_t child(uint32_t p,uint8_t y){
    for(uint32_t k=r[p].edge;k;k=r[k].edge){++arcs;if(r[k].total==y)return r[k].count;}
    return 0;
 }
 std::vector<uint32_t> path(){
    if(4*(X(h.size())+1)>scratch)throw std::length_error("old path scratch");
    std::vector<uint32_t> p;p.reserve(h.size()+1);if(X(4)*p.capacity()>scratch)throw std::length_error("old path actual capacity");p.push_back(1);
    for(auto i=h.rbegin();i!=h.rend();++i){auto k=child(p.back(),*i);if(!k)break;p.push_back(k);}
    return p;
 }
 R inverse(uint8_t y,Factor* f,uint32_t& nf){
    auto p=path();std::array<bool,256> ex{};U available=256;R z=one;nf=0;
    auto step=[&](U a,U b){if(!b||nf>=257)throw std::domain_error("actual old inverse factor");if(f)f[nf]={a,b};++nf;z=rat(z,a,b);};
    for(auto i=p.rbegin();i!=p.rend();++i){
      U n0=0,d=0,c=0;
      for(uint32_t k=r[*i].count;k;k=r[k].edge){++count_visits;auto a=r[k];if(!ex[a.total]){n0+=a.count;++d;if(a.total==y)c=a.count;}}
      if(!d)continue;
      if(c){step(n0+(d==available?0:d),c);return z;}
      if(d>=available)throw std::domain_error("old escape");
      step(n0+d,d);
      for(uint32_t k=r[*i].count;k;k=r[k].edge)if(!ex[r[k].total]){ex[r[k].total]=true;--available;}
    }
    if(!available||ex[y])throw std::domain_error("old fallback");step(available,1);return z;
 }
 void law(R* out){
    auto p=path();std::array<bool,256> ex{};U k=256;R z=one;
    for(unsigned i=0;i<256;++i)out[i]=zero;
    for(auto i=p.rbegin();i!=p.rend();++i){
      U n0=0,d=0;
      for(uint32_t j=r[*i].count;j;j=r[j].edge)if(!ex[r[j].total]){n0+=r[j].count;++d;}
      if(!d)continue;U den=n0+(d==k?0:d);
      for(uint32_t j=r[*i].count;j;j=r[j].edge)if(!ex[r[j].total]){out[r[j].total]=rat(z,r[j].count,den);ex[r[j].total]=true;}
      k-=d;if(!k)break;z=rat(z,d,n0+d);
    }
    if(k){R q=rat(z,1,k);for(unsigned i=0;i<256;++i)if(!ex[i])out[i]=q;}
 }
 void observe(uint8_t y){
    // Explicit cap is NOT semantic drop: need physical space for
    // actual allocation iff semantic room remains. Rollback once
    // any physical/exponent/count resource refuses.
    if(n==UINT64_MAX)throw std::overflow_error("old position");
    size_t H=h.size();if(H<depth&&H>=hcap)throw std::length_error("old history resource");
    U m=checked(3*(X(H)+1));
    if(checked(X(m)*sizeof(Journal)+H+1)>scratch)throw std::length_error("old transaction scratch");
    if(m>SIZE_MAX/sizeof(Journal))throw std::length_error("old journal address extent");
    std::vector<Journal> J;J.reserve(size_t(m));
    std::vector<uint8_t> hh;hh.reserve(std::min<U>(hcap,H+1));
    if(depth){size_t b=(H==depth)?1:0;hh.insert(hh.end(),h.begin()+b,h.end());hh.push_back(y);}
    if(X(J.capacity())*sizeof(Journal)+hh.capacity()>scratch)throw std::length_error("old actual transaction capacity");
    uint32_t u0=used;U d0=dropped;
    auto set=[&](uint32_t i,PRec a){if(i<u0){if(J.size()>=m)throw std::length_error("old journal proof");J.push_back({i,r[i]});}r[i]=a;};
    auto alloc=[&](PRec a)->uint32_t{if(used>=semantic)return 0;if(used>=physical)throw std::length_error("old physical record cap");uint32_t i=used++;r[i]=a;return i;};
    auto update=[&](uint32_t p){
      auto a=r[p];for(uint32_t k=a.count;k;k=r[k].edge){++count_visits;auto b=r[k];if(b.total==y){
        if(b.count==UINT32_MAX||a.total==UINT32_MAX)throw std::overflow_error("old count");
        ++b.count;++a.total;set(k,b);set(p,a);return;}}
      uint32_t k=alloc({a.count,1,y});if(k){a.count=k;++a.total;set(p,a);}else ++dropped;
    };
    try{
      uint32_t p=1;update(p);
      for(auto i=h.rbegin();i!=h.rend();++i){
        uint32_t k=child(p,*i);
        if(!k){
          if(U(used)+2>semantic){++dropped;break;}
          k=alloc({0,0,0});auto a=r[p];uint32_t t=alloc({a.edge,k,*i});need(k&&t);a.edge=t;set(p,a);
        }
        p=k;update(p);
      }
    }catch(...){for(auto i=J.rbegin();i!=J.rend();++i)r[i->i]=i->old;used=u0;dropped=d0;throw;}
    h.swap(hh);++n;
 }
};

// Actual whole field descriptors. Gate action list CSR; all
// epsilon destinations strictly increase, except positive byte
// consumption can return to any valid gate after emission.
enum Kind:uint32_t{GO=0,RAW=1,LIT=2,ATOM=3,STOP=4};
struct Action{uint32_t kind,id;R w;};
struct Raw{uint32_t dest,first,count,pad;R hazard,cont,escape;};
struct Byte{uint32_t y,pad;R w;};
struct Lit{uint32_t offset,len,dest,pad;};
struct Node{uint32_t first,count;};
struct Edge{uint32_t y,child;};
struct Map{uint32_t first,count,base,dense;};
struct Mass{uint32_t node,pad;R term,strict;};
struct Comp{uint32_t map,pad;R coef;};
struct Atom{uint32_t dest,root,first,count;};
static_assert(sizeof(Action)==40&&sizeof(Raw)==112&&sizeof(Byte)==40&&sizeof(Lit)==16&&sizeof(Node)==8&&sizeof(Edge)==8&&sizeof(Map)==16&&sizeof(Mass)==72&&sizeof(Comp)==40&&sizeof(Atom)==16,"field ABI");
struct In{
 uint32_t ng,na,nr,nb,nl,nw,nn,ne,nm,nc,nk,nt;
 const uint32_t* offsets;const Action* actions;const Raw* raw;const Byte* bytes;const Lit* lit;const uint8_t* words;
 const Node* node;const Edge* edge;const Map* map;const Mass* mass;const Comp* comp;const Atom* atom;
};
static_assert(sizeof(In)==48+12*sizeof(void*),"field descriptor ABI");
struct Ready{uint32_t kind,id,pos,pad;R a;};
static_assert(sizeof(Ready)==48,"ready record ABI");
bool less(const Ready&a,const Ready&b){return std::tie(a.kind,a.id,a.pos)<std::tie(b.kind,b.id,b.pos);}
bool equal(const Ready&a,const Ready&b){return a.kind==b.kind&&a.id==b.id&&a.pos==b.pos;}
bool range(U at,U count,U n){return at<=n&&count<=n-at;}

class Field{
 public:
 In I0;U cap;
 std::vector<R> G;
 std::vector<Ready> V,H;
 R Z=one,nextZ=zero;
 U ready_visits=0,gate_visits=0,appended=0,map_queries=0,peak_ready=0,peak_named=0,bytes=0;
 Field(const In&i,U c,R base,R grammar):I0(i),cap(c){
   validate();G.resize(i.ng);reserve(checked(2*X(i.na)+2),H);
   launch_raw(0,base);gate(0,grammar);close();
   V.swap(H);Z=one;peak_ready=V.size();peak_named=named();
 }
 U named()const{return checked(X(G.capacity())*sizeof(R)+X(V.capacity()+H.capacity())*sizeof(Ready));}
 void check_mem(U extra=0){U n=checked(X(named())+extra);if(n>cap)throw std::length_error("field packet cap");peak_named=std::max(peak_named,n);}
 void reserve(U n,std::vector<Ready>&A){
   if(n>SIZE_MAX/sizeof(Ready))throw std::length_error("ready extent");
   if(n>A.capacity()){check_mem(checked(X(n)*sizeof(Ready)));A.reserve(size_t(n));check_mem();}
 }
 void validate(){
   const auto&i=I0;need(i.ng&&i.nr&&i.offsets&&i.raw);
   need(i.offsets[0]==0&&i.offsets[i.ng]==i.na);
   need(!i.na||i.actions);need(!i.nb||i.bytes);need(!i.nl||i.lit);need(!i.nw||i.words);
   need(!i.nn||i.node);need(!i.ne||i.edge);need(!i.nm||i.map);need(!i.nc||i.mass);need(!i.nk||i.comp);need(!i.nt||i.atom);
   need(X(i.ng)*sizeof(R)<=cap);
   for(uint32_t j=0;j<i.nr;++j){
     auto r=i.raw[j];need((r.dest==NIL||r.dest<i.ng)&&range(r.first,r.count,i.nb)&&!r.pad&&valid(r.hazard)&&valid(r.cont)&&valid(r.escape));
     U last=0;bool first=true;for(U k=r.first;k<U(r.first)+r.count;++k){auto b=i.bytes[k];need(b.y<256&&!b.pad&&valid(b.w)&&(first||last<b.y));first=false;last=b.y;}
   }
   need(i.raw[0].dest==NIL);
   for(uint32_t j=0;j<i.nl;++j){auto l=i.lit[j];need(range(l.offset,l.len,i.nw)&&l.dest<i.ng&&!l.pad);}
   for(uint32_t j=0;j<i.nn;++j){auto a=i.node[j];need(range(a.first,a.count,i.ne));U last=0;bool first=true;for(U k=a.first;k<U(a.first)+a.count;++k){auto e=i.edge[k];need(e.y<256&&e.child<i.nn&&(first||e.y>last));first=false;last=e.y;}}
   for(uint32_t j=0;j<i.nm;++j){
     auto m=i.map[j];need(range(m.first,m.count,i.nc)&&m.dense<=1);
     if(m.dense)need(range(m.base,m.count,i.nn));
     U last=0;bool first=true;
     for(U k=m.first;k<U(m.first)+m.count;++k){auto x=i.mass[k];need(x.node<i.nn&&!x.pad&&valid(x.term)&&valid(x.strict)&&(first||x.node>last));if(m.dense)need(x.node==m.base+(k-m.first));first=false;last=x.node;}
   }
   for(uint32_t j=0;j<i.nk;++j){auto x=i.comp[j];need(x.map<i.nm&&!x.pad&&valid(x.coef));}
   for(uint32_t j=0;j<i.nt;++j){auto a=i.atom[j];need(a.dest<i.ng&&a.root<i.nn&&range(a.first,a.count,i.nk));}
   for(uint32_t g=0;g<i.ng;++g){need(i.offsets[g]<=i.offsets[g+1]&&i.offsets[g+1]<=i.na);
     for(U k=i.offsets[g];k<i.offsets[g+1];++k){auto a=i.actions[k];need(valid(a.w));
       switch(a.kind){
        case GO:need(a.id>g&&a.id<i.ng);break;
        case RAW:need(a.id<i.nr&&(i.raw[a.id].dest==NIL||i.raw[a.id].dest>g));break;
        case LIT:need(a.id<i.nl&&(i.lit[a.id].len||i.lit[a.id].dest>g));break;
        case ATOM:need(a.id<i.nt&&i.atom[a.id].dest>g);break;
        case STOP:need(a.id==0);break;
        default:need(false);
       }
     }
   }
   // Proper law is guaranteed by actual canonical owner compiler,
   // not by arbitrary boxes/descriptors alone. No external program
   // may claim normalization merely from these layout checks.
 }
 void emit(uint32_t kind,uint32_t id,uint32_t pos,R a){
   if(!nz(a))return;if(H.size()>=H.capacity())throw std::length_error("actual ready append proof");
   H.push_back({kind,id,pos,0,a});++appended;
 }
 void gate(uint32_t g,R a){if(nz(a))G[g]=plus(G[g],a);}
 void launch_raw(uint32_t id,R a){
   auto r=I0.raw[id];R s=times(a,r.hazard);
   if(r.dest==NIL)emit(STOP,0,0,s);else gate(r.dest,s);
   emit(RAW,id,0,times(a,r.cont));
 }
 void launch_lit(uint32_t id,uint32_t pos,R a){auto w=I0.lit[id];if(pos==w.len)gate(w.dest,a);else emit(LIT,id,pos,a);}
 uint32_t child(uint32_t node,uint8_t y)const{
   auto x=I0.node[node];if(!x.count)return NIL;
   const Edge*p=I0.edge+x.first,*e=p+x.count;
   p=std::lower_bound(p,e,y,[](const Edge&a,uint8_t b){return a.y<b;});
   return p!=e&&p->y==y?p->child:NIL;
 }
 Mass cell(uint32_t mid,uint32_t node){
   ++map_queries;auto m=I0.map[mid];
   if(m.dense){if(node>=m.base&&U(node)-m.base<m.count)return I0.mass[m.first+node-m.base];return {node,0,zero,zero};}
   if(!m.count)return {node,0,zero,zero};
   const Mass*p=I0.mass+m.first,*e=p+m.count;
   p=std::lower_bound(p,e,node,[](const Mass&a,uint32_t b){return a.node<b;});
   return p!=e&&p->node==node?*p:Mass{node,0,zero,zero};
 }
 // kind0 term, kind1 strict, kind2 total; strict already exact
 // nonnegative count difference in actual owner compiler.
 R mass(uint32_t aid,uint32_t node,unsigned kind){
   auto a=I0.atom[aid];R q=zero;
   for(U j=a.first;j<U(a.first)+a.count;++j){auto c=I0.comp[j];auto m=cell(c.map,node);R t=kind==0?m.term:kind==1?m.strict:plus(m.term,m.strict);q=plus(q,times(c.coef,t));}
   return q;
 }
 void launch_atom(uint32_t id,uint32_t node,R a){
   auto t=I0.atom[id];gate(t.dest,times(a,mass(id,node,0)));
   if(nz(mass(id,node,1)))emit(ATOM,id,node,a);
 }
 R byte_weight(uint32_t id,uint8_t y,R old){
   auto r=I0.raw[id];R q=times(r.escape,old);if(!r.count)return q;
   const Byte*p=I0.bytes+r.first,*e=p+r.count;
   p=std::lower_bound(p,e,y,[](const Byte&a,uint8_t b){return a.y<b;});
   if(p!=e&&p->y==y)q=plus(q,p->w);return q;
 }
 R total(const std::vector<Ready>&A){
   R q=zero;for(auto a:A)q=plus(q,a.kind==ATOM?times(a.a,mass(a.id,a.pos,1)):a.a);return q;
 }
 void close(){
   for(uint32_t g=0;g<I0.ng;++g){
     ++gate_visits;R q=G[g];if(!nz(q))continue;
     for(U k=I0.offsets[g];k<I0.offsets[g+1];++k){
       auto a=I0.actions[k];R z=times(q,a.w);if(!nz(z))continue;
       switch(a.kind){
         case GO:gate(a.id,z);break;
         case RAW:launch_raw(a.id,z);break;
         case LIT:launch_lit(a.id,0,z);break;
         case ATOM:launch_atom(a.id,I0.atom[a.id].root,z);break;
         case STOP:emit(STOP,0,0,z);break;
       }
     }
   }
   // Exact identity (not probabilistic hash). Positivity allows
   // arbitrary deterministic summation order, outward intervals.
   std::sort(H.begin(),H.end(),less);size_t n=0;
   for(size_t i=0;i<H.size();++i){if(n&&equal(H[n-1],H[i]))H[n-1].a=plus(H[n-1].a,H[i].a);else H[n++]=H[i];}
   H.resize(n);nextZ=total(H);if(!nz(nextZ))throw std::domain_error("observed input impossible/unresolved");
 }
 R prepare(uint8_t y,R old){
   need(valid(old)&&old.lo.m&&cmp(old.hi,one.hi)<=0);
   if(bytes==UINT64_MAX)throw std::overflow_error("field input position");
   // One ready emission may append two (base STOP + raw), and
   // each gate action at most two, hence exact conservative bound.
   U n=checked(2*(X(V.size())+I0.na)+2);reserve(n,H);H.clear();std::fill(G.begin(),G.end(),zero);
   for(auto a:V){
     ++ready_visits;
     switch(a.kind){
      case RAW:launch_raw(a.id,times(a.a,byte_weight(a.id,y,old)));break;
      case LIT:{auto l=I0.lit[a.id];if(I0.words[l.offset+a.pos]==y)launch_lit(a.id,a.pos+1,a.a);break;}
      case ATOM:{uint32_t k=child(a.pos,y);if(k!=NIL)launch_atom(a.id,k,a.a);break;}
      case STOP:break;
     }
   }
   close();return prob(divide(nextZ,Z));
 }
 void commit(){V.swap(H);Z=nextZ;++bytes;peak_ready=std::max<U>(peak_ready,V.size());}
 R stop_mass()const{for(auto a:V)if(a.kind==STOP)return prob(a.a);return zero;}
 R stop_prob()const{return prob(divide(stop_mass(),Z));}
 R target(uint8_t y,R old){
   R q=zero;for(auto a:V){
     if(a.kind==RAW)q=plus(q,times(a.a,byte_weight(a.id,y,old)));
     else if(a.kind==LIT){auto l=I0.lit[a.id];if(I0.words[l.offset+a.pos]==y)q=plus(q,a.a);}
     else if(a.kind==ATOM){auto k=child(a.pos,y);if(k!=NIL)q=plus(q,times(a.a,mass(a.id,k,2)));}
   }
   return prob(divide(q,Z));
 }
 void law(const R*old,R*out){for(unsigned y=0;y<256;++y)out[y]=target(uint8_t(y),old[y]);out[256]=stop_prob();}
};
struct PStats{U semantic,physical,used,depth,history,n,dropped,arcs,count_visits,record_capacity,history_capacity;};
struct FStats{U bytes,ready,peak_ready,ready_visits,gate_visits,appended,map_queries,retained_named,peak_named;};
static_assert(sizeof(PStats)==88&&sizeof(FStats)==72,"runtime stats ABI");
int code()noexcept{try{throw;}catch(const std::bad_alloc&){return 2;}catch(const std::length_error&){return 2;}catch(const std::overflow_error&){return 3;}catch(...){return 1;}}
}
extern "C"{
using namespace np;
void*np_pp_open(uint32_t depth,U semantic_bytes,U physical_bytes,U history_cap,U scratch,int*error)noexcept{
 try{auto*p=new PPM(depth,semantic_bytes,physical_bytes,history_cap,scratch);if(error)*error=0;return p;}catch(...){if(error)*error=code();return nullptr;}
}
void np_pp_close(void*p)noexcept{delete static_cast<PPM*>(p);}
int np_pp_info(void*p,PStats*s)noexcept{
 if(!p||!s)return 1;auto&q=*static_cast<PPM*>(p);*s={q.semantic,q.physical,q.used,q.depth,q.h.size(),q.n,q.dropped,q.arcs,q.count_visits,q.r.capacity(),q.h.capacity()};return 0;
}
// Trusted same-CP export/import packet, not proof arbitrary history
// reachable. Python binding validates exact structural state before
// import; no mutable source bytes sent outside caller.
int np_pp_export(void*p,PRec*r,U nr,uint8_t*h,U nh)noexcept{
 if(!p)return 1;auto&q=*static_cast<PPM*>(p);if(nr!=q.used||nh!=q.h.size()||!r||(nh&&!h))return 1;
 std::memcpy(r,q.r.data(),size_t(nr)*sizeof(PRec));if(nh)std::memcpy(h,q.h.data(),size_t(nh));return 0;
}
int np_pp_import(void*p,const PRec*r,U nr,const uint8_t*h,U nh,U n,U dropped)noexcept{
 try{if(!p||!r)return 1;auto&q=*static_cast<PPM*>(p);need(nr>=2&&nr<=q.physical&&nh==std::min<U>(q.depth,n)&&nh<=q.hcap&&(!nh||h));
 // Caller actual trusted validated PPM.read snapshot.
 std::vector<uint8_t>H;if(nh)H.assign(h,h+nh);
 std::memcpy(q.r.data(),r,size_t(nr)*sizeof(PRec));q.h.swap(H);q.used=uint32_t(nr);q.n=n;q.dropped=dropped;return 0;}catch(...){return code();}
}
void*np_field_open(const In*i,U cap,const R*base,const R*grammar,int*error)noexcept{
 try{need(i&&base&&grammar&&valid(*base)&&valid(*grammar));auto*p=new Field(*i,cap,*base,*grammar);if(error)*error=0;return p;}catch(...){if(error)*error=code();return nullptr;}
}
void np_field_close(void*p)noexcept{delete static_cast<Field*>(p);}
int np_field_info(void*p,FStats*s)noexcept{
 try{if(!p||!s)return 1;auto&q=*static_cast<Field*>(p);*s={q.bytes,q.V.size(),q.peak_ready,q.ready_visits,q.gate_visits,q.appended,q.map_queries,q.named(),q.peak_named};return 0;}catch(...){return code();}
}
int np_field_stop(void*p,R*whole,R*conditional)noexcept{
 try{if(!p||!whole||!conditional)return 1;auto&q=*static_cast<Field*>(p);*whole=q.stop_mass();*conditional=q.stop_prob();return 0;}catch(...){return code();}
}
int np_field_law(void*p,void*old,R*out)noexcept{
 try{if(!p||!old||!out)return 1;R B[256];static_cast<PPM*>(old)->law(B);static_cast<Field*>(p)->law(B,out);return 0;}catch(...){return code();}
}
// Exact one old query+commit per actual byte. For source prefill,
// n is count of already observed bytes (never target length fed
// to model). Optional complete old inverse/conditional output and
// exact factor tape. A failed cut is NOT committed. No STOP forced.
int np_feed(void*field,void*old,const uint8_t*data,U n,R*inverse,R*conditional,Factor*tape,U tape_cap,U*offsets,U*committed,U*written,double seconds)noexcept{
 if(!field||!old||(!data&&n)||!committed||!written||((tape||offsets)&&(!tape||!offsets))||!std::isfinite(seconds)||seconds<=0)return 1;
 *committed=0;*written=0;if(offsets)offsets[0]=0;
 try{
   auto&F=*static_cast<Field*>(field);auto&P=*static_cast<PPM*>(old);
   auto start=std::chrono::steady_clock::now();
   for(U i=0;i<n;++i){
     if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=seconds)throw std::length_error("native cooperative deadline");
     Factor a[257];uint32_t k=0;R z=P.inverse(data[i],tape?a:nullptr,k);
     if(tape&&k>tape_cap-*written)throw std::length_error("exact old tape cap");
     R p=prob(divide(one,z));R q=F.prepare(data[i],p);
     P.observe(data[i]);F.commit();
     if(inverse)inverse[i]=z;if(conditional)conditional[i]=q;
     if(tape){std::memcpy(tape+*written,a,k*sizeof(Factor));*written+=k;offsets[i+1]=*written;}
     *committed=i+1;
   }
   return 0;
 }catch(...){return code();}
}
// Same observed source-only fixed law from externally supplied
// actual inverse boxes, NO old state commit. Explicit distinct
// route (ledger scorer), not online deployment evidence.
int np_feed_packet(void*field,const uint8_t*data,const R*inverse,U n,R*conditional,U*committed,double seconds)noexcept{
 if(!field||(!data&&n)||(!inverse&&n)||!committed||!std::isfinite(seconds)||seconds<=0)return 1;*committed=0;
 try{auto&F=*static_cast<Field*>(field);auto start=std::chrono::steady_clock::now();for(U i=0;i<n;++i){if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=seconds)throw std::length_error("native cooperative deadline");need(valid(inverse[i])&&inverse[i].lo.m);R p=prob(divide(one,inverse[i]));R q=F.prepare(data[i],p);F.commit();if(conditional)conditional[i]=q;*committed=i+1;}return 0;}catch(...){return code();}
}
}

