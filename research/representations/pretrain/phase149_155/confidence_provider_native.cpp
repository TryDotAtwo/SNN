// Generic exact causal ancestor-address/age provider. No probability
// or mass packet needed. Shared runtime for ROP-derived public confidence.
#include "public_odds_native.cpp"
namespace confidence_provider {
using namespace ncl_online;using public_odds_native::ClockGuard;using public_odds_native::room;
using public_odds_native::payload;using public_odds_native::aligned;using public_odds_native::addU;
constexpr uint32_t NO=UINT32_MAX;constexpr U MISSING=UINT64_MAX;
struct Rule{U lo,hi;uint32_t rate[6];};
struct Input{
 const uint8_t*raw;U N;const uint32_t*leaf;const U*off;U docs;const U*mask;
 U leaves,maxdoc;const uint32_t*recipe;const uint32_t*address;const Rule*rules;U nr;
 const uint32_t*first;const uint32_t*parent;const U*age;U keys,warm,write_start;
};
struct Stats{
 U requested=0,visited=0,docs=0,recipe_calls=0,present=0,missing=0,nonneutral=0,keys=0,recipes=0,
 searches=0,comps=0,writes=0,queue_growth=0,queue_peak_records=0,named=0,named_peak=0,complete=0,reason=0,
 output_width=0,output_written=0,rate_check=0,rate_checked=0,max_age=0;
 double prepare_seconds=0,scan_seconds=0,seconds=0;
};
static_assert(sizeof(Rule)==40&&sizeof(Input)==144&&sizeof(Stats)==208);
struct Ring{
 std::vector<U>data;U start=0,n=0,epoch=MISSING;
 U at(U j)const{return data[(start+j)%data.size()];}
 void reset(U d){if(epoch!=d){start=n=0;epoch=d;}}
 void pop(){start=(start+1)%data.size();--n;}
};
struct Query{U pos=MISSING;uint32_t recipe=0,rate=0;unsigned prev=0,group=2;};
struct Provider{
 const Input&x;ClockGuard&T;Stats&S;U cap,nrates;std::vector<Ring>Q;W named=0;U records=0;
 Provider(const Input&a,U rates,U memory,ClockGuard&t,Stats&s):x(a),T(t),S(s),cap(memory),nrates(rates){
  if(x.N>SIZE_MAX/sizeof(uint32_t)||x.docs>=SIZE_MAX/sizeof(U)||x.leaves>=NO||!x.leaves||x.keys>=NO||!x.nr||x.nr>=NO||
     !nrates||nrates>NO||x.N&&(!x.raw||!aligned(x.leaf,alignof(uint32_t)))||
     !aligned(x.off,alignof(U))||!aligned(x.mask,alignof(U))||!aligned(x.recipe,alignof(uint32_t))||
     !aligned(x.address,alignof(uint32_t))||!aligned(x.rules,alignof(Rule))||!aligned(x.first,alignof(uint32_t))||
     x.keys&&(!aligned(x.parent,alignof(uint32_t))||!aligned(x.age,alignof(U)))||x.off[0]||x.off[x.docs]!=x.N||
     !x.warm||x.maxdoc==MISSING)throw std::invalid_argument("actual causal age packet");
  U n=0,maxd=0;for(U j=0;j<4;j++)n+=__builtin_popcountll(x.mask[j]);
  if(!n||n==256)throw std::invalid_argument("actual nontrivial group");
  for(U d=0;d<x.docs;d++){T.check();if(x.off[d]>x.off[d+1])throw std::invalid_argument("actual document framing");maxd=std::max(maxd,x.off[d+1]-x.off[d]);}
  if(maxd!=x.maxdoc)throw std::invalid_argument("actual maximum document");
  for(U j=0;j<x.nr;j++){T.check();auto&r=x.rules[j];
   if(!r.lo||r.hi<r.lo||r.lo>x.maxdoc+1)throw std::invalid_argument("actual bounded age rule");
   for(auto y:r.rate)if(y>=nrates||!j&&y)throw std::invalid_argument("actual decoded rate reference");
  }
  for(U j=0;j<x.keys;j++){T.check();if(!x.age[j]||x.age[j]>x.maxdoc||x.parent[j]!=NO&&x.parent[j]>=j)throw std::invalid_argument("actual compressed ancestor order");}
  for(U j=0;j<x.leaves;j++){T.check();auto r=x.recipe[j],k=x.address[j],f=x.first[j];
   if(r>=x.nr||f!=NO&&f>=x.keys||k!=NO&&(k>=x.keys||!r||x.rules[r].lo>x.age[k])||r&&k==NO&&x.rules[r].lo<=x.maxdoc)
    throw std::invalid_argument("actual decoded leaf/age mapping");
  }
  room(sizeof(Provider)+W(x.keys)*sizeof(Ring),cap);Q.resize(x.keys);named=sizeof(Provider)+payload(Q);charge();
  S.requested=x.N;S.keys=x.keys;S.recipes=x.nr-1;
 }
 void charge(){room(named,cap);S.named=checked(named);S.named_peak=std::max(S.named_peak,S.named);}
 bool inside(uint8_t c)const{return (x.mask[c>>6]>>(c&63))&1;}
 void grow(Ring&r,U limit){
  U a=r.data.size();if(a>=limit)throw std::logic_error("actual causal ring limit");
  U b=a?std::min(limit,a>UINT64_MAX/2?UINT64_MAX:2*a):1;
  room(named+W(b)*sizeof(U),cap);std::vector<U>v(static_cast<size_t>(b));W extra=payload(v);
  room(named+extra,cap);S.named_peak=std::max(S.named_peak,checked(named+extra));
  for(U j=0;j<r.n;j++)v[j]=r.at(j);
  U old=r.data.capacity();r.data.swap(v);r.start=0;named+=extra;named-=W(old)*sizeof(U);
  records=addU(records,b-a);S.queue_peak_records=std::max(S.queue_peak_records,records);S.queue_growth=addU(S.queue_growth);charge();
 }
 U latest(uint32_t k,U d,U pos,U depth,const Rule&r){
  if(k==NO||depth<r.lo)return MISSING;
  Ring&z=Q[k];if(z.epoch!=d||!z.n)return MISSING;
  S.searches=addU(S.searches);U cut=pos-r.lo,lo=0,hi=z.n;
  while(lo<hi){T.check();U m=lo+(hi-lo)/2;S.comps=addU(S.comps);
   if(z.at(m)<=cut)lo=m+1;else hi=m;}
  if(!lo)return MISSING;U p=z.at(lo-1);return pos-p>r.hi?MISSING:p;
 }
 Query query(U d,U i,U depth,uint32_t l){
  if(l>=x.leaves)throw std::invalid_argument("actual prebyte leaf");
  Query a;a.prev=depth&&inside(x.raw[i-1]);if(depth<x.warm||!x.recipe[l])return a;
  a.recipe=x.recipe[l];auto&r=x.rules[a.recipe];a.pos=latest(x.address[l],d,i,depth,r);
  if(a.pos!=MISSING){if(a.pos>=i||a.pos<x.off[d])throw std::logic_error("actual causal prior position");
   a.group=inside(x.raw[a.pos]);S.present=addU(S.present);S.max_age=std::max(S.max_age,i-a.pos);
  }else S.missing=addU(S.missing);
  a.rate=r.rate[3*a.prev+a.group];S.recipe_calls=addU(S.recipe_calls);S.nonneutral=addU(S.nonneutral,a.rate!=0);return a;
 }
 void write(uint32_t l,U d,U pos,U depth){
  if(depth<x.write_start)return;
  for(uint32_t k=x.first[l];k!=NO;k=x.parent[k]){
   T.check();Ring&r=Q[k];r.reset(d);U A=x.age[k];
   if(depth+1>=A){U lim=pos+1-A;if(pos<=lim){r.start=r.n=0;}else while(r.n>1&&r.at(1)<=lim)r.pop();}
   if(r.n==r.data.size())grow(r,A);
   r.data[(r.start+r.n)%r.data.size()]=pos;++r.n;S.writes=addU(S.writes);
  }
 }
};
static U maxword(unsigned w){return w==8?UINT64_MAX:(U(1)<<(8*w))-1;}
static U readword(const void*p,unsigned w,U i){
 if(w==1)return static_cast<const uint8_t*>(p)[i];if(w==2)return static_cast<const uint16_t*>(p)[i];
 if(w==4)return static_cast<const uint32_t*>(p)[i];return static_cast<const U*>(p)[i];
}
static void putword(void*p,unsigned w,U i,U a){
 if(w==1)static_cast<uint8_t*>(p)[i]=uint8_t(a);else if(w==2)static_cast<uint16_t*>(p)[i]=uint16_t(a);
 else if(w==4)static_cast<uint32_t*>(p)[i]=uint32_t(a);else static_cast<U*>(p)[i]=a;
}
} // namespace
extern "C" int confidence_provider_schedule(const confidence_provider::Input*in,uint64_t rates,
 void*remote,unsigned width,const void*expected,unsigned ewidth,uint64_t cap,double sec,confidence_provider::Stats*stats){
 using namespace confidence_provider;using namespace ncl_online;
 if(!stats)return 1;confidence_provider::Stats S;auto t=Clock::now();
 try{
  if(!in||!cap||!remote||(width!=1&&width!=2&&width!=4&&width!=8)||!aligned(remote,width)||
     W(in->N)*width>SIZE_MAX||in->N>maxword(width)-1||
     expected&&((ewidth!=1&&ewidth!=2&&ewidth!=4)||!aligned(expected,ewidth)||W(in->N)*ewidth>SIZE_MAX||rates-1>maxword(ewidth))||
     !expected&&ewidth)throw std::invalid_argument("actual complete provider output ABI");
  S.output_width=width;S.rate_check=expected!=nullptr;confidence_provider::ClockGuard T(sec);
  confidence_provider::Provider P(*in,rates,cap,T,S);S.prepare_seconds=T.elapsed_now();auto q=Clock::now();
  U inactive=maxword(width),missing=inactive-1;
  for(U d=0;d<in->docs;d++){
   T.check();U a=in->off[d],b=in->off[d+1];
   for(U i=a;i<b;i++){
    T.check();auto l=in->leaf[i];auto v=P.query(d,i,i-a,l);
    if(expected){if(readword(expected,ewidth,i)!=v.rate)throw std::invalid_argument("actual prior verified rate ID mismatch");S.rate_checked=addU(S.rate_checked);}
    P.write(l,d,i,i-a);
    putword(remote,width,i,!v.recipe?inactive:v.pos==MISSING?missing:v.pos);
    S.output_written=addU(S.output_written);S.visited=addU(S.visited);
   }S.docs=addU(S.docs);
  }
  T.check();S.scan_seconds=elapsed(q);S.complete=1;
 }catch(const std::length_error&){S.reason=2;}catch(const std::bad_alloc&){S.reason=2;}catch(...){S.reason=1;}
 S.seconds=elapsed(t);*stats=S;return 0;
}

