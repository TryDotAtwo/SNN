// Exact directed BPX one-parent forest score. Actual frozen parent + µ
// packets; no raw loader, old observer, fit, or posterior approximation.
#include "confidence_provider_native.cpp"
namespace bpx_forest_native {
using namespace ncl_online;using namespace confidence_provider;
using public_odds_native::Score;using public_odds_native::addQI;using public_odds_native::tick;
using Scalar=public_odds_native::Scalar;using QI=frozen_context::QI;
struct Mean{I lo,hi;};
struct Plan{uint32_t row,port;}; // root0, latest1, previous2, generic fallback3
struct Row{R p[4];};
struct Input{
 const uint8_t*raw;U N;const Mean*mean;U scale;const uint32_t*leaf;const U*off;U docs;const U*mask;
 const void*remote;U pwidth,leaves;const uint32_t*recipe;U nrecipe,warm,write_start;
 const uint32_t*dispatch;U ncalls;const Plan*plans;const Row*rows;U nrows,modes;
};
struct Stats{
 U requested=0,visited=0,docs=0,born=0,recipe_calls=0,selected_calls=0,nonneutral=0,edges=0,roots=0,
  parent_support=0,neutral_skips=0,mean_reads=0,full_messages=0,full_root_factors=0,det_factors=0,hard_factors=0,
  gauge_shifts=0,dense_docs=0,sparse_docs=0,message_peak=0,mark_peak=0,rank_peak=0,named=0,named_peak=0,
  log_calls=0,log_hits=0,forced_cuts=0,support_mean_reads=0,complete=0,reason=0;
 double validate_seconds=0,prepare_seconds=0,score_seconds=0,seconds=0;
};
static_assert(sizeof(Mean)==16&&sizeof(Plan)==8&&sizeof(Row)==128&&sizeof(Input)==168&&sizeof(Stats)==272);
struct Msg{R a,b;};
static_assert(sizeof(Msg)==64);
struct Feature{U parent=MISSING;uint32_t row=0;unsigned root_state=0;bool born=false,active=false,called=false,forced=false;};
static Scalar minS(Scalar a,Scalar b){return cmpS(a,b)<=0?a:b;}
static Scalar maxS(Scalar a,Scalar b){return cmpS(a,b)>=0?a:b;}
static R hull(R a,R b){return kr({minS(a.lo,b.lo),maxS(a.hi,b.hi)});}
static bool eqR(R a,R b){return !cmpS(a.lo,b.lo)&&!cmpS(a.hi,b.hi);}
static bool unit(R a){return eqR(a,one());}
static bool contains_one(R a){return cmpS(a.lo,one().lo)<=0&&cmpS(a.hi,one().hi)>=0;}
struct Gain{QI lo=0,hi=0;};
struct Runtime{
 const Input&x;ClockGuard&T;Stats&S0;U cap;unsigned bits;
 std::vector<U>mark,rank;std::vector<Msg>message;bool dense=false;
 std::vector<frozen_context::LogSlot>empty;frozen_context::Score tele;frozen_context::Log log;Gain G[3];
 Runtime(const Input&a,U memory,unsigned b,ClockGuard&t,Stats&s):x(a),T(t),S0(s),cap(memory),bits(b),log(bits,empty,tele){validate();S0.requested=x.N;}
 W bytes()const{return sizeof(Runtime)+payload(mark)+payload(rank)+payload(message);}
 void check(){T.check();auto z=bytes();room(z,cap);S0.named=checked(z);S0.named_peak=std::max(S0.named_peak,S0.named);}
 bool inside(uint8_t c)const{return (x.mask[c>>6]>>(c&63))&1;}
 void validate(){
  if(x.N>SIZE_MAX/sizeof(Mean)||x.N>SIZE_MAX/sizeof(uint32_t)||x.docs>=SIZE_MAX/sizeof(U)||!x.scale||x.scale>INT64_MAX/2||
   !x.leaves||x.leaves>=UINT32_MAX||!x.nrecipe||x.nrecipe>=UINT32_MAX||!x.ncalls||x.ncalls>=UINT32_MAX||
   !x.nrows||x.nrows>=UINT32_MAX||!x.warm||!x.modes||x.modes>=8||
   !aligned(x.off,alignof(U))||!aligned(x.mask,alignof(U))||!aligned(x.recipe,alignof(uint32_t))||
   !aligned(x.dispatch,alignof(uint32_t))||!aligned(x.plans,alignof(Plan))||!aligned(x.rows,alignof(Row))||
   (x.pwidth!=1&&x.pwidth!=2&&x.pwidth!=4&&x.pwidth!=8)||x.N>maxword(x.pwidth)-1||
   W(x.N)*x.pwidth>SIZE_MAX||x.N&&(!x.raw||!aligned(x.mean,alignof(Mean))||!aligned(x.leaf,alignof(uint32_t))||!aligned(x.remote,x.pwidth))||
   x.off[0]||x.off[x.docs]!=x.N)
    throw std::invalid_argument("actual BPX forest source ABI");
  U n=0;for(U j=0;j<4;j++)n+=__builtin_popcountll(x.mask[j]);if(!n||n==256)throw std::invalid_argument("actual BPX fair proper group");
  for(U d=0;d<x.docs;d++){T.check();if(x.off[d]>x.off[d+1])throw std::invalid_argument("actual BPX framing");}
  for(U j=0;j<x.leaves;j++){T.check();if(x.recipe[j]>=x.nrecipe)throw std::invalid_argument("actual BPX recipe ID");}
  for(U j=0;j<3*x.nrecipe;j++){T.check();if(x.dispatch[j]>=x.ncalls)throw std::invalid_argument("actual BPX decoded call ID");}
  for(U j=0;j<x.nrows;j++){T.check();auto r=x.rows[j];
   for(U k=0;k<4;k++){auto p=frozen_context::proper(r.p[k]);if(!p.lo.m||!j&&!eqR(p,kd(one(),2)))throw std::invalid_argument("actual strict BPX probability");}
   for(U k=0;k<2;k++)if(!contains_one(kp(r.p[2*k],r.p[2*k+1])))throw std::invalid_argument("actual proper BPX row enclosure");
  }
  for(U j=0;j<5*x.ncalls;j++){T.check();auto a=x.plans[j];if(a.row>=x.nrows||a.port>3||j<5&&(a.row||a.port)||
     !a.port&&(!eqR(x.rows[a.row].p[0],x.rows[a.row].p[2])||!eqR(x.rows[a.row].p[1],x.rows[a.row].p[3])))
    throw std::invalid_argument("actual BPX effective local plan");}
  check();
 }
 Feature resolve(U d,U t){
  U depth=t-x.off[d],a=x.off[d];uint32_t l=x.leaf[t];if(l>=x.leaves)throw std::invalid_argument("actual BPX prebyte leaf");
  uint32_t r=depth>=x.warm?x.recipe[l]:0;U p=readword(x.remote,x.pwidth,t),inactive=maxword(x.pwidth),missing=inactive-1;
  Feature f;f.active=r!=0;f.born=depth>=x.write_start;
  if((p!=inactive)!=f.active)throw std::invalid_argument("actual BPX recipe coverage");
  if(p!=inactive&&p!=missing){if(p>=t||p<a||p-a<x.write_start)throw std::invalid_argument("actual BPX earlier born parent");}
  else p=MISSING;
  if(!f.born)return f;
  U q=depth&&depth-1>=x.write_start?t-1:MISSING;
  unsigned prev=depth?inside(x.raw[t-1]):2,pat=(p!=MISSING?1:0)+(q!=MISSING?2:0);if(p!=MISSING&&p==q)pat=4;
  uint32_t k=x.dispatch[3*U(r)+prev];f.called=k!=0;
  auto z=x.plans[5*U(k)+pat];if(z.port==3)throw std::domain_error("actual multi-parent BPX requires generic exact route");
  f.row=z.row;f.parent=z.port==1?p:z.port==2?q:MISSING;
  if(z.port&&f.parent==MISSING)throw std::logic_error("actual BPX effective parent availability");
  if(f.parent!=MISSING){auto m=x.mean[f.parent];I s=I(x.scale);S0.support_mean_reads=addU(S0.support_mean_reads);
   if(m.lo< -s||m.hi>s||m.lo>m.hi)throw std::invalid_argument("actual prior directed mean grid");
   if(m.lo==m.hi&&(m.lo==s||m.lo== -s)){if(inside(x.raw[f.parent])!=(m.lo==s))throw std::invalid_argument("actual forced mean/group agreement");f.root_state=m.lo==s?0:1;f.parent=MISSING;f.forced=true;}
  }
  return f;
 }
 void count(Feature f){
  S0.recipe_calls=addU(S0.recipe_calls,f.active);S0.born=addU(S0.born,f.born);if(!f.born)return;
  S0.selected_calls=addU(S0.selected_calls,f.called);S0.nonneutral=addU(S0.nonneutral,f.row!=0);S0.forced_cuts=addU(S0.forced_cuts,f.forced);
  if(f.parent==MISSING)S0.roots=addU(S0.roots);else S0.edges=addU(S0.edges);
 }
 bool hit(U p)const{return (mark[p>>6]>>(p&63))&1;}
 U index(U p)const{
  if(dense)return p;U q=p>>6;U low=p&63;U mask=low?((U(1)<<low)-1):0;
  return rank[q]+__builtin_popcountll(mark[q]&mask);
 }
 Msg identity()const{return {one(),one()};}
 void prep(U d){
  U a=x.off[d],b=x.off[d+1],n=b-a,words=n/64+(n%64!=0);
  room(bytes()+W(words)*sizeof(U),cap);mark.assign(words,0);check();S0.mark_peak=std::max(S0.mark_peak,U(mark.size()));
  U h=0;
  for(U t=a;t<b;t++){T.check();auto f=resolve(d,t);count(f);
   if(f.parent!=MISSING){U p=f.parent-a;if(!hit(p)){mark[p>>6]|=U(1)<<(p&63);h=addU(h);}}}
  S0.parent_support=addU(S0.parent_support,h);
  W dbytes=W(n)*sizeof(Msg),sbytes=W(h)*sizeof(Msg)+W(words+1)*sizeof(U);dense=dbytes<=sbytes;
  W need=dense?dbytes:sbytes;room(bytes()+need,cap);
  if(dense){message.assign(n,identity());S0.dense_docs=addU(S0.dense_docs);}
  else{rank.resize(words+1);rank[0]=0;for(U j=0;j<words;j++){T.check();rank[j+1]=rank[j]+__builtin_popcountll(mark[j]);}
   if(rank.back()!=h)throw std::logic_error("actual BPX sparse support rank");message.assign(h,identity());S0.sparse_docs=addU(S0.sparse_docs);}
  check();S0.message_peak=std::max(S0.message_peak,U(message.size()));S0.rank_peak=std::max(S0.rank_peak,U(rank.size()));
 }
 void clear_doc(){std::vector<U>().swap(mark);std::vector<U>().swap(rank);std::vector<Msg>().swap(message);check();}
 Mean mu(U t){auto m=x.mean[t];I s=I(x.scale);if(m.lo< -s||m.hi>s||m.lo>m.hi)throw std::invalid_argument("actual directed neutral mean grid");S0.mean_reads=addU(S0.mean_reads);return m;}
 R dotpoint(R a,R b,I m,bool half){
  U s=x.scale,d=half?2*s:s;R p=kd(ki(U(I(s)+m)),d),q=kd(ki(U(I(s)-m)),d);
  return kp(kt(a,p),kt(b,q));
 }
 R dot(R a,R b,Mean m,bool half=false){
  R z=dotpoint(a,b,m.lo,half);return m.lo==m.hi?z:hull(z,dotpoint(a,b,m.hi,half));
 }
 R rowdot(const Row&r,unsigned i,Mean m){return dot(r.p[2*i],r.p[2*i+1],m);}
 R det(const Row&r,Mean child,Mean parent){
  // Bilinear rectangle extrema: keep SAME child endpoint across both
  // row rewards, actual parent simplex sum one.
  auto at=[&](I m){R a=dotpoint(r.p[0],r.p[1],m,false),b=dotpoint(r.p[2],r.p[3],m,false);return dot(a,b,parent,true);};
  R z=at(child.lo);return child.lo==child.hi?z:hull(z,at(child.hi));
 }
 void loggain(unsigned mode,R z){
  z=kr(z);if(!z.lo.m)throw std::length_error("actual BPX positive interval lower unavailable");
  if(unit(z))return;
  auto a=log.interval(z);addQI(G[mode].lo,a.first);addQI(G[mode].hi,a.second);
 }
 Scalar shift(Scalar a,I k){
  if(!a.m)return a;QI e=QI(a.e)-QI(k);
  if(e<=-(QI(1)<<61)||e>=(QI(1)<<61))throw std::length_error("actual BPX common dyadic gauge exponent");
  a.e=I(e);return a;
 }
 void gauge(Msg&z){
  auto h=maxS(z.a.hi,z.b.hi);if(!h.m)throw std::logic_error("actual positive BPX message");
  I k=h.e+63;if(!k)return;
  z.a=kr({shift(z.a.lo,k),shift(z.a.hi,k)});z.b=kr({shift(z.b.lo,k),shift(z.b.hi,k)});
  QI t;if(__builtin_mul_overflow(QI(k),QI(1)<<bits,&t))throw std::length_error("actual BPX gauge score extent");
  addQI(G[0].lo,t);addQI(G[0].hi,t);S0.gauge_shifts=addU(S0.gauge_shifts);
 }
 void evaluate(U d,U t,Feature f){
  if(!f.born)return;
  U a=x.off[d],depth=t-a;bool full=x.modes&1,detached=x.modes&2,hard=x.modes&4;
  bool haschild=full&&hit(depth);
  if(f.row==0&&f.parent==MISSING&&!haschild){S0.neutral_skips=addU(S0.neutral_skips);return;}
  const auto&r=x.rows[f.row];Mean m=mu(t);
  if(f.parent!=MISSING){
   if(detached){loggain(1,det(r,m,mu(f.parent)));S0.det_factors=addU(S0.det_factors);}
   if(hard){loggain(2,rowdot(r,inside(x.raw[f.parent])?0:1,m));S0.hard_factors=addU(S0.hard_factors);}
   if(full){
    Msg v=haschild?message[index(depth)]:identity();
    Msg z{dot(kt(r.p[0],v.a),kt(r.p[1],v.b),m),dot(kt(r.p[2],v.a),kt(r.p[3],v.b),m)};
    U p=f.parent-a;if(!hit(p))throw std::logic_error("actual BPX marked parent support");
    auto&u=message[index(p)];u={kt(u.a,z.a),kt(u.b,z.b)};gauge(u);S0.full_messages=addU(S0.full_messages);
   }
  }else{
   R local=(f.row==0||!m.lo&&!m.hi)?one():rowdot(r,f.root_state,m);
   if(detached&&f.row){loggain(1,local);S0.det_factors=addU(S0.det_factors);}
   if(hard&&f.row){loggain(2,local);S0.hard_factors=addU(S0.hard_factors);}
   if(full){
    R z=local;if(haschild){auto v=message[index(depth)];z=dot(kt(r.p[2*f.root_state],v.a),kt(r.p[2*f.root_state+1],v.b),m);}
    loggain(0,z);S0.full_root_factors=addU(S0.full_root_factors);
   }
  }
 }
 void run(Score*out){
  for(U d=0;d<x.docs;d++){
   T.check();auto now=Clock::now();
   if(x.modes&1)prep(d);
   S0.prepare_seconds+=elapsed(now);now=Clock::now();
   U a=x.off[d],b=x.off[d+1];
   // Reverse source factor elimination; every actual parent index is
   // earlier. Controls use only observed prior/current unary values.
   for(U t=b;t>a;){T.check();--t;auto f=resolve(d,t);if(!(x.modes&1))count(f);evaluate(d,t,f);S0.visited=addU(S0.visited);}
   S0.score_seconds+=elapsed(now);clear_doc();S0.docs=addU(S0.docs);
  }
  T.check();if(S0.edges+S0.roots!=S0.born||x.modes&1&&S0.full_messages!=S0.edges)throw std::logic_error("actual complete BPX forest receipt");
  for(unsigned m=0;m<3;m++)if(x.modes&(1<<m))out[m]={tick(G[m].lo),tick(G[m].hi)};
  S0.log_calls=tele.log_calls;S0.log_hits=tele.log_hits;
 }
};
} // namespace
extern "C" int bpx_forest_score(const bpx_forest_native::Input*in,public_odds_native::Score*out,uint64_t cap,unsigned bits,double sec,bpx_forest_native::Stats*stats){
 using namespace bpx_forest_native;using namespace ncl_online;
 if(!stats)return 1;bpx_forest_native::Stats S0;auto t=Clock::now();
 try{
  if(!in||!cap||bits<2||bits>55||!confidence_provider::aligned(out,alignof(public_odds_native::Score)))throw std::invalid_argument("actual BPX source score ABI");
  confidence_provider::ClockGuard T(sec);bpx_forest_native::Runtime X(*in,cap,bits,T,S0);S0.validate_seconds=T.elapsed_now();
  X.run(out);T.check();S0.complete=1;
 }catch(const std::domain_error&){S0.reason=3;}catch(const std::length_error&){S0.reason=2;}catch(const std::bad_alloc&){S0.reason=2;}catch(...){S0.reason=1;}
 S0.seconds=elapsed(t);*stats=S0;return 0;
}

