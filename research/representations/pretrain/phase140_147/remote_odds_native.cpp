// Independent portable ROP1 directed source score. Existing old DGR
// group-mass packet; exact decoded BOP correction at actual active cuts.
// No old observer, data loader, target labels besides actual observed byte.
#include "public_odds_native.cpp"
namespace remote_odds_native {
using namespace ncl_online;using public_odds_native::Rate;using public_odds_native::Row;using public_odds_native::Score;
using public_odds_native::Tick;using public_odds_native::ClockGuard;using public_odds_native::room;
using public_odds_native::payload;using public_odds_native::aligned;using public_odds_native::addU;
using public_odds_native::addcount;using public_odds_native::addQI;using public_odds_native::tick;
using public_odds_native::point;using public_odds_native::denom;using public_odds_native::predict;
using public_odds_native::validateRate;
using QI=frozen_context::QI;constexpr uint32_t NO=UINT32_MAX;
struct Rule{U lo,hi;uint32_t rate[6];};
struct Input{
 const uint8_t*raw;U N;const R*q;const uint32_t*leaf;const U*off;U docs;const U*mask;
 U leaves,maxdoc;const uint32_t*old_map;U old_warm;
 const uint32_t*recipe;const uint32_t*address;const Rule*rules;U nr;
 const uint32_t*first;const uint32_t*parent;const U*age;U keys,warm,write_start;
};
struct Stats{
 U requested=0,visited=0,active=0,docs=0,old_corrected=0,rate_count=0,keys=0,recipes=0,
 searches=0,comps=0,writes=0,queue_growth=0,queue_peak_records=0,named=0,named_peak=0,
 log_calls=0,log_hits=0,complete=0,reason=0,id_width=0,id_written=0;
 double prepare_seconds=0,scan_seconds=0,seconds=0;
};
static_assert(sizeof(Rule)==40&&sizeof(Input)==168&&sizeof(Stats)==192);
struct Ring{
 std::vector<U>data;U start=0,n=0,epoch=UINT64_MAX;
 U at(U j)const{return data[(start+j)%data.size()];}
 void reset(U d){if(epoch!=d){start=n=0;epoch=d;}}
 void pop(){start=(start+1)%data.size();--n;}
};
struct Runner{
 const Input&x;ClockGuard&T;Stats&S;U cap;
 std::vector<Ring>Q;std::vector<Row>cnt;
 W named=0;U records=0;
 Runner(const Input&a,const Rate*old,U nold,const Rate*rates,U nrate,U memory,ClockGuard&t,Stats&s):
  x(a),T(t),S(s),cap(memory){
  if(x.N>SIZE_MAX/sizeof(R)||x.N>SIZE_MAX/sizeof(uint32_t)||x.docs>=SIZE_MAX/sizeof(U)||
     x.leaves>UINT32_MAX||!x.leaves||x.keys>=NO||!x.nr||x.nr>=NO||!nold||!nrate||nrate>NO||
     x.N&&(!x.raw||!aligned(x.q,alignof(R))||!aligned(x.leaf,alignof(uint32_t)))||
     !aligned(x.off,alignof(U))||!aligned(x.mask,alignof(U))||
     !aligned(x.old_map,alignof(uint32_t))||!aligned(x.recipe,alignof(uint32_t))||
     !aligned(x.address,alignof(uint32_t))||!aligned(x.rules,alignof(Rule))||
     !aligned(x.first,alignof(uint32_t))||x.keys&&(!aligned(x.parent,alignof(uint32_t))||!aligned(x.age,alignof(U)))||
     !aligned(old,alignof(Rate))||!aligned(rates,alignof(Rate))||x.off[0]||x.off[x.docs]!=x.N||
     !x.warm||x.maxdoc==UINT64_MAX||!x.old_warm)
    throw std::invalid_argument("ROP complete actual decoded source ABI");
  U n=0,maxd=0;for(U j=0;j<4;j++)n+=__builtin_popcountll(x.mask[j]);
  if(!n||n==256)throw std::invalid_argument("ROP actual nontrivial group");
  for(U d=0;d<x.docs;d++){T.check();if(x.off[d]>x.off[d+1])throw std::invalid_argument("ROP framing");maxd=std::max(maxd,x.off[d+1]-x.off[d]);}
  if(maxd!=x.maxdoc)throw std::invalid_argument("ROP actual max document");
  for(U j=0;j<nold;j++){T.check();validateRate(old[j]);}
  for(U j=0;j<nrate;j++){T.check();validateRate(rates[j]);}
  if(old[0].sign||rates[0].sign)throw std::invalid_argument("ROP neutral rate ID zero");
  for(U j=0;j<x.nr;j++){
   T.check();const auto&r=x.rules[j];if(!r.lo||r.hi<r.lo||r.lo>x.maxdoc+1)throw std::invalid_argument("ROP age rule");
   for(auto y:r.rate)if(y>=nrate||!j&&y)throw std::invalid_argument("ROP actual rate reference");
  }
  for(U j=0;j<x.keys;j++){T.check();if(!x.age[j]||x.age[j]>x.maxdoc||x.parent[j]!=NO&&x.parent[j]>=j)throw std::invalid_argument("ROP required ancestor chain");}
  for(U j=0;j<x.leaves;j++){
   T.check();auto r=x.recipe[j],k=x.address[j],f=x.first[j];
   if(r>=x.nr||f!=NO&&f>=x.keys||x.old_map[2*j]>=nold||x.old_map[2*j+1]>=nold||
      k!=NO&&(k>=x.keys||!r||x.rules[r].lo>x.age[k])||
      r&&k==NO&&x.rules[r].lo<=x.maxdoc)
    throw std::invalid_argument("ROP actual decoded leaf/address/rate map");
  }
  W need=sizeof(Runner)+W(x.keys)*sizeof(Ring)+W(nrate)*sizeof(Row);room(need,cap);
  Q.resize(x.keys);cnt.resize(nrate);named=sizeof(Runner)+payload(Q)+payload(cnt);charge();
  S.requested=x.N;S.rate_count=nrate;S.keys=x.keys;S.recipes=x.nr-1;
 }
 void charge(){room(named,cap);S.named=checked(named);S.named_peak=std::max(S.named_peak,S.named);}
 bool inside(uint8_t c)const{return (x.mask[c>>6]>>(c&63))&1;}
 void grow(Ring&r,U limit){
  U a=r.data.size();if(a>=limit)throw std::logic_error("ROP causal ring width");
  U b=a?std::min(limit,a>UINT64_MAX/2?UINT64_MAX:2*a):1;
  room(named+W(b)*sizeof(U),cap);std::vector<U>v(static_cast<size_t>(b));
  W extra=payload(v);room(named+extra,cap);S.named_peak=std::max(S.named_peak,checked(named+extra));
  for(U j=0;j<r.n;j++)v[j]=r.at(j);
  U oldcap=r.data.capacity();r.data.swap(v);r.start=0;
  named+=extra;named-=W(oldcap)*sizeof(U);records=addU(records,b-a);
  S.queue_peak_records=std::max(S.queue_peak_records,records);S.queue_growth=addU(S.queue_growth);charge();
 }
 void write(uint32_t k,U d,U pos,U depth){
  Ring&r=Q[k];r.reset(d);U A=x.age[k]; // positive max requested lower age for this exact address
  if(depth+1>=A){
   U lim=pos+1-A;
   if(pos<=lim){r.start=r.n=0;}
   else while(r.n>1&&r.at(1)<=lim)r.pop();
  }
  if(r.n==r.data.size())grow(r,A);
  r.data[(r.start+r.n)%r.data.size()]=pos;++r.n;S.writes=addU(S.writes);
 }
 uint32_t read(uint32_t k,U d,U pos,U depth,const Rule&r){
  if(k==NO||depth<r.lo)return 2;
  Ring&z=Q[k];if(z.epoch!=d||!z.n)return 2;
  S.searches=addU(S.searches);U cut=pos-r.lo,lo=0,hi=z.n;
  while(lo<hi){T.check();U m=lo+(hi-lo)/2;S.comps=addU(S.comps);
   if(z.at(m)<=cut)lo=m+1;else hi=m;}
  if(!lo)return 2;
  U p=z.at(lo-1);return pos-p>r.hi?2:U(inside(x.raw[p]));
 }
 static void store_id(void*a,unsigned width,U pos,uint32_t id){
  if(!a)return;
  if(width==1)static_cast<uint8_t*>(a)[pos]=uint8_t(id);
  else if(width==2)static_cast<uint16_t*>(a)[pos]=uint16_t(id);
  else static_cast<uint32_t*>(a)[pos]=id;
 }
 Score walk(const Rate*old,const Rate*rates,void*ids,unsigned width,unsigned bits){
  std::vector<frozen_context::LogSlot>empty;frozen_context::Score tel;frozen_context::Log log(bits,empty,tel);
  auto now=Clock::now();QI low=0,high=0;S.prepare_seconds=T.elapsed_now();
  for(U d=0;d<x.docs;d++){
   T.check();auto b=x.off[d],e=x.off[d+1];
   for(U i=b;i<e;i++){
    T.check();U dep=i-b;uint32_t l=x.leaf[i];if(l>=x.leaves)throw std::invalid_argument("ROP actual prebyte leaf");
    uint32_t ir=0;bool y=inside(x.raw[i]);uint32_t r=x.recipe[l];bool prev=dep&&inside(x.raw[i-1]);
    if(dep>=x.warm&&r){
     auto&a=x.rules[r];uint32_t rem=read(x.address[l],d,i,dep,a);ir=a.rate[3*prev+rem];
    }
    if(ir){
     R q=frozen_context::proper(x.q[i]);uint32_t o=dep>=x.old_warm?x.old_map[2*l+prev]:0;
     if(o){q=kr({predict(old[o],point(q.lo)).lo,predict(old[o],point(q.hi)).hi});S.old_corrected=addU(S.old_corrected);}
     auto z=log.interval(denom(rates[ir],q));addcount(low,z.second,1,true);addcount(high,z.first,1,true);
     S.active=addU(S.active);
    }
    auto&c=cnt[ir];c.n=addU(c.n);c.y=addU(c.y,y);
    if(dep>=x.write_start){
     for(uint32_t k=x.first[l];k!=NO;k=x.parent[k]){T.check();write(k,d,i,dep);}
    }
    // Output only after the actual read, reward, and causal write all
    // completed. A partial receipt never exposes an accepted packet.
    store_id(ids,width,i,ir);if(ids)S.id_written=addU(S.id_written);
    S.visited=addU(S.visited);
   }
   S.docs=addU(S.docs);
  }
  for(U j=1;j<cnt.size();j++){T.check();if(cnt[j].y){
   auto z=log.interval(rates[j].value);addcount(low,z.first,cnt[j].y);addcount(high,z.second,cnt[j].y);
  }}
  T.check();S.scan_seconds=elapsed(now);S.log_calls=tel.log_calls;S.log_hits=tel.log_hits;return {tick(low),tick(high)};
 }
};
} // namespace 
extern "C" int remote_odds_score(const remote_odds_native::Input*in,const public_odds_native::Rate*old,uint64_t nold,
 const public_odds_native::Rate*rates,uint64_t nrate,public_odds_native::Score*out,public_odds_native::Row*counts,
 void*ids,unsigned width,uint64_t cap,unsigned bits,double sec,remote_odds_native::Stats*stats){
 using namespace remote_odds_native;using namespace ncl_online;
 if(!stats)return 1;remote_odds_native::Stats S;auto t=Clock::now();
 try{
  if(!in||!cap||bits<2||bits>55||!remote_odds_native::aligned(out,alignof(public_odds_native::Score))||!remote_odds_native::aligned(counts,alignof(public_odds_native::Row))||
     ids&&(width!=1&&width!=2&&width!=4||!aligned(ids,width)||W(in->N)*width>SIZE_MAX||
          width==1&&nrate>256||width==2&&nrate>65536)||!ids&&width)
    throw std::invalid_argument("ROP actual output ABI");
  S.id_width=width;remote_odds_native::ClockGuard T(sec);remote_odds_native::Runner X(*in,old,nold,rates,nrate,cap,T,S);
  auto ans=X.walk(old,rates,ids,width,bits);T.check();
  std::copy(X.cnt.begin(),X.cnt.end(),counts);*out=ans;S.complete=1;
 }catch(const std::length_error&){S.reason=2;}catch(const std::bad_alloc&){S.reason=2;}catch(...){S.reason=1;}
 S.seconds=elapsed(t);*stats=S;return 0;
}

