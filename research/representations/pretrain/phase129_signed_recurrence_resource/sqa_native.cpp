// Native SQA1 finite signed projective byte algebra, fixed-CP source authority.
// SQA1 rounding is model semantics, not approximation of an unrounded recurrence.
// One shared old-target stream; exact state, proper rational readout, directed R32 score.
// No source file loader. Python canonical CP validation and provenance binding required.
#include "ncl_online.cpp"
#include <cstring>
#include <climits>
namespace sqa_native {
using namespace ncl_online;
using QI=frozen_context::QI;
using ScoreLog=frozen_context::Log;
static_assert(sizeof(long)==8 && sizeof(U)==8 && sizeof(R)==32);

static Big mag(const Big&x){Big z;mpz_abs(z.get_mpz_t(),x.get_mpz_t());return z;}
static U ubits(const Big&x){return x==0?0:mpz_sizeinbase(x.get_mpz_t(),2);}
static Big b64(int64_t x){return Big(long(x));}
static U abs64(int64_t x){return x<0?U(-(x+1))+1:U(x);}
static W limbs(U bits){return W(std::max<U>(1,bits/GMP_NUMB_BITS+U(bits%GMP_NUMB_BITS!=0)))*sizeof(mp_limb_t);}
static U ceil_log(U n){return n<=1?0:64-__builtin_clzll(n-1);}
static U sum_bits(U a,U b){return checked(W(a)+b);}
static W zalloc(const Big&z){return W(z.get_mpz_t()->_mp_alloc)*sizeof(mp_limb_t);}
static Big signedbig(QI x){W z=x<0?W(-(x+1))+1:W(x);Big r=big(z);if(x<0)r=-r;return r;}
struct Meter{
 U cap;W used=0;Clock::time_point start;double seconds;
 Meter(U cap_,double sec):cap(cap_),start(Clock::now()),seconds(sec){
  if(!cap||!std::isfinite(sec)||sec<=0)throw std::invalid_argument("SQA resources");}
 void check()const{frozen_context::timecheck(start,seconds);}
 void add(W n){check();if(n>W(cap)-used)throw std::length_error("SQA named preprocessing allocation allowance");used+=n;}
 template<class T>void reserve(std::vector<T>&x,U n){
  if(n<x.size()||n>SIZE_MAX/sizeof(T))throw std::length_error("SQA vector extent");
  // Count the new capacity, including overlap with old allocation.
  if(n<=x.capacity())return;add(W(n)*sizeof(T));x.reserve(size_t(n));
  if(x.capacity()>n)add(W(x.capacity()-n)*sizeof(T));
 }
};
struct Bytes{const uint8_t*p=nullptr;U n=0;};
static bool equal(Bytes a,Bytes b){return a.n==b.n&&(!a.n||!std::memcmp(a.p,b.p,size_t(a.n)));}
struct Code{
 const uint8_t*p;U left;Meter&M;
 Code(Bytes b,Meter&m):p(b.p),left(b.n),M(m){if(left&&!p||left>SIZE_MAX)throw std::invalid_argument("SQA wire extent");}
 unsigned byte(){M.check();if(!left)throw std::invalid_argument("SQA truncated wire");unsigned b=*p++;--left;return b;}
 U uint_(){
  U n=0;unsigned sh=0,k=0,b;
  do{b=byte();++k;if(sh>=64||(U(b&127)>(UINT64_MAX>>sh)))throw std::length_error("SQA actual native extent");n|=U(b&127)<<sh;if(b&128)sh+=7;}while(b&128);
  if(k>1&&!(b&127))throw std::invalid_argument("SQA noncanonical ULEB");return n;
 }
 Big uintbig(){
  const uint8_t*a=p;U z=0;unsigned c;
  do{c=byte();++z;}while(c&128);
  if(z>1&&!(c&127))throw std::invalid_argument("SQA noncanonical ULEB");
  U k=checked(W(z)*7);if(k>ULONG_MAX)throw std::length_error("SQA native GMP bit index");
  M.add(limbs(k));Big v;mpz_realloc2(v.get_mpz_t(),std::max<U>(1,k));
  for(U i=0;i<z;++i){M.check();unsigned b=a[i]&127;for(unsigned j=0;j<7;++j)if(b&(1u<<j))mpz_setbit(v.get_mpz_t(),mp_bitcnt_t(i*7+j));}
  return v;
 }
 Big signed_(){Big x=uintbig();bool neg=mpz_odd_p(x.get_mpz_t());x>>=1;if(neg){++x;x=-x;}return x;}
 Bytes take(U n){if(n>left)throw std::invalid_argument("SQA truncated field");auto a=p;p+=n;left-=n;return{a,n};}
 Bytes blob(){return take(uint_());}
 void finish(){if(left)throw std::invalid_argument("SQA trailing wire");}
};
struct BT{U i;Big x;};
struct ST{U i;int64_t x;};
static std::vector<BT> vec(Code&C,U n){
 unsigned mode=C.byte();std::vector<BT> V;
 if(mode>1)throw std::invalid_argument("SQA vector tag");
 U k=mode?C.uint_():n;if(k>n||k>C.left/(mode?2:1))throw std::invalid_argument("SQA vector declared extent");
 C.M.reserve(V,k);U prev=0;
 for(U j=0;j<k;++j){
  U i=mode?C.uint_():j;Big x=C.signed_();
  if(i>=n||mode&&(j&&i<=prev||x==0))throw std::invalid_argument("SQA canonical sparse vector");
  if(x!=0)V.push_back({i,std::move(x)});prev=i;
 }
 return V;
}
struct State{
 U n=0,k=0;bool small=true;
 std::vector<int64_t>D;std::vector<ST>S;std::vector<BT>G;
 bool dense()const{return !D.empty();}
 int64_t at64(U i)const{
  if(dense())return D[i];auto j=std::lower_bound(S.begin(),S.end(),i,[](const ST&a,U b){return a.i<b;});return j!=S.end()&&j->i==i?j->x:0;
 }
 const Big* atbig(U i)const{
  auto j=std::lower_bound(G.begin(),G.end(),i,[](const BT&a,U b){return a.i<b;});return j!=G.end()&&j->i==i?&j->x:nullptr;
 }
 W named()const{
  W z=W(D.capacity())*sizeof(int64_t)+W(S.capacity())*sizeof(ST)+W(G.capacity())*sizeof(BT);
  for(auto&x:G)z+=zalloc(x.x);return z;
 }
 // Ascending nonzero sequence, without scanning a sparse state's n coordinates.
 struct Cursor{
  const State&x;U j=0;Cursor(const State&x_):x(x_){skip();}
  void skip(){if(x.dense())while(j<x.n&&!x.D[j])++j;}
  bool end()const{return x.dense()?j==x.n:j==(x.small?x.S.size():x.G.size());}
  U index()const{return x.dense()?j:x.small?x.S[j].i:x.G[j].i;}
  int64_t s()const{return x.dense()?x.D[j]:x.S[j].x;}
  const Big&b()const{return x.G[j].x;}
  int sign()const{return x.small?(s()<0?-1:1):mpz_sgn(b().get_mpz_t());}
  void advance(){++j;skip();}
 };
 static int compare(const State&a,const State&b){
  if(a.n!=b.n||a.small!=b.small)throw std::logic_error("SQA state ABI");
  if(a.dense()&&b.dense())return a.D<b.D?-1:b.D<a.D?1:0;
  Cursor i(a),j(b);
  while(!i.end()||!j.end()){
   if(j.end()||(!i.end()&&i.index()<j.index()))return i.sign();
   if(i.end()||j.index()<i.index())return -j.sign();
   int c=a.small?(i.s()<j.s()?-1:i.s()>j.s()?1:0):mpz_cmp(i.b().get_mpz_t(),j.b().get_mpz_t());
   if(c)return c;i.advance();j.advance();
  }return 0;
 }
};
static State fromsmall(U n,std::vector<ST>&&v){
 State x;x.n=n;x.k=v.size();x.small=true;
 // Named storage dominance; not a throughput threshold.
 if(W(n)*sizeof(int64_t)<=W(v.capacity())*sizeof(ST)&&x.k){
  if(n>SIZE_MAX/sizeof(int64_t))throw std::length_error("SQA dense state extent");x.D.assign(size_t(n),0);for(auto&q:v)x.D[q.i]=q.x;
 }else x.S=std::move(v);return x;
}
static State frombig(U n,bool small,std::vector<BT>&&v){
 if(small){std::vector<ST>s;s.reserve(v.size());for(auto&q:v){
   if(!mpz_fits_slong_p(q.x.get_mpz_t()))throw std::logic_error("SQA narrow grid");s.push_back({q.i,int64_t(q.x.get_si())});}
  return fromsmall(n,std::move(s));}
 State x;x.n=n;x.k=v.size();x.small=false;x.G=std::move(v);return x;
}
static State gridstate(Code&C,U n,const Big&B,bool small){
 auto v=vec(C,n);Big m=0;
 for(auto&q:v)m=std::max(m,mag(q.x));
 if(m>B||m!=0&&m!=B||!v.empty()&&v[0].x<0)throw std::invalid_argument("SQA canonical actual grid state");
 C.M.add(W(v.size())*sizeof(ST)+std::min(W(n)*sizeof(int64_t),W(v.size())*sizeof(ST)));
 return frombig(n,small,std::move(v));
}
struct Row{
 std::vector<int64_t>D;std::vector<ST>S;std::vector<BT>G;
 bool fast=true;U dotbits=0,nnz=0;
 W named()const{
  W z=W(D.capacity())*sizeof(int64_t)+W(S.capacity())*sizeof(ST)+W(G.capacity())*sizeof(BT);
  for(auto&q:G)z+=zalloc(q.x);return z;
 }
 int64_t dot64(const State&x)const{
  if(!fast||!x.small)throw std::logic_error("SQA narrow row proof");
  int64_t z=0;
  // Every product and partial sum proved in [-INT64_MAX,INT64_MAX].
  if(!D.empty()){
   if(x.dense())for(U i=0;i<D.size();++i)z+=D[i]*x.D[i];
   else for(auto&q:x.S)z+=D[q.i]*q.x;
  }else if(x.dense())for(auto&q:S)z+=q.x*x.D[q.i];
  else if(W(S.size())*ceil_log(checked(W(x.S.size())+1))>=W(S.size())+x.S.size()){
   U i=0,j=0;while(i<S.size()&&j<x.S.size()){
    if(S[i].i<x.S[j].i)++i;else if(x.S[j].i<S[i].i)++j;else{z+=S[i++].x*x.S[j++].x;}
   }
  }else for(auto&q:S)z+=q.x*x.at64(q.i);
  return z;
 }
 Big dotbig(const State&x)const{
  if(fast)return b64(dot64(x));
  Big z=0;for(auto&q:G)if(x.small){
   int64_t a=x.at64(q.i);if(a>0)mpz_addmul_ui(z.get_mpz_t(),q.x.get_mpz_t(),U(a));else if(a<0)mpz_submul_ui(z.get_mpz_t(),q.x.get_mpz_t(),abs64(a));
  }else if(auto*a=x.atbig(q.i))mpz_addmul(z.get_mpz_t(),q.x.get_mpz_t(),a->get_mpz_t());
  return z;
 }
};
static Row row(Code&C,U n,const Big&B,bool small){
 Row r;auto v=vec(C,n);r.nnz=v.size();if(v.empty())return r;
 U width=0;for(auto&q:v)width=std::max(width,ubits(q.x));C.M.add(3*limbs(sum_bits(sum_bits(width,ceil_log(v.size())),ubits(B))));
 Big h=0;for(auto&q:v)h+=mag(q.x);h*=B;r.dotbits=ubits(h);
 r.fast=small&&h<=LONG_MAX;
 if(r.fast){
  // Both exact row layouts. Dense only if its named field bytes <= CSR values+indices.
  if(W(n)*sizeof(int64_t)<=W(v.size())*sizeof(ST)){
   C.M.reserve(r.D,n);r.D.resize(size_t(n),0);for(auto&q:v)r.D[q.i]=q.x.get_si();
  }else{C.M.reserve(r.S,v.size());for(auto&q:v)r.S.push_back({q.i,q.x.get_si()});}
 }else r.G=std::move(v);
 return r;
}
struct ORow{U i;Row r;};
struct Op{
 std::vector<ORow>A;bool fast=true;U dotbits=0;
 W named()const{W z=W(A.capacity())*sizeof(ORow);for(auto&q:A)z+=q.r.named();return z;}
};
struct SStats{U narrow_updates=0,wide_updates=0,changes=0,identities=0,head_updates=0,narrow_energy=0,wide_energy=0;};
struct Structure{
 U n=0,bitsB=0,B64=0,maxk=0,maxdot=0;
 Big B;bool small=true;
 State initial,x;std::vector<Op>ops;std::array<U,256>action;std::vector<uint8_t>wire;
 Structure(Bytes b,Meter&M){
  Code C(b,M);n=C.uint_();B=C.uintbig();if(!n||B<=0)throw std::invalid_argument("SQA state grid");
  bitsB=ubits(B);small=mpz_fits_slong_p(B.get_mpz_t());if(small)B64=B.get_ui();
  initial=gridstate(C,n,B,small);maxk=initial.k;
  U nr=C.uint_();if(W(n)*nr>C.left)throw std::invalid_argument("SQA actual operation row count");
  M.reserve(ops,nr);
  for(U j=0;j<nr;++j){
   Op o;
   for(U i=0;i<n;++i){
    Row r=row(C,n,B,small);if(!r.nnz)continue;
    if(o.A.size()==o.A.capacity())M.reserve(o.A,std::min(n,checked(W(o.A.size())*2+1)));
    o.fast&=r.fast;o.dotbits=std::max(o.dotbits,r.dotbits);o.A.push_back({i,std::move(r)});
   }maxk=std::max<U>(maxk,o.A.size());maxdot=std::max(maxdot,o.dotbits);ops.push_back(std::move(o));
  }
  action.fill(UINT64_MAX);U a=C.uint_();if(a>256)throw std::invalid_argument("SQA byte action count");int prev=-1;
  for(U j=0;j<a;++j){unsigned c=C.byte();U k=C.uint_();if(int(c)<=prev||k>=nr)throw std::invalid_argument("SQA actual action reference");action[c]=k;prev=c;}
  C.finish();M.reserve(wire,b.n);wire.assign(b.p,b.p+b.n);
  M.add(initial.named());x=initial;
 }
 W named()const{W z=zalloc(B)+initial.named()+x.named()+W(ops.capacity())*sizeof(Op)+wire.capacity();for(auto&o:ops)z+=o.named();return z;}
 // Worst **logical** current state and temporary simultaneous row-output,
 // rounding and destination fields, from real row support and widths.
 // GMP multiplication implementation scratch/allocator external hard AS.
 W state_bound()const{
  W k=maxk;return std::max(initial.named(),small?k*sizeof(ST):k*(sizeof(BT)+limbs(bitsB)));
 }
 W scratch_bound()const{
  U t=sum_bits(bitsB,maxdot);
  W k=maxk;
  // Current old state counted separately. During the wide update, the
  // signed dot record vector, rounded sparse grid, and converted narrow
  // sparse/dense destination coexist. Explicit arithmetic temporaries:
  // maxabs, product, quotient, remainder, twice remainder, signed dot.
  return k*(sizeof(BT)+limbs(maxdot)+sizeof(BT)+limbs(bitsB)+sizeof(ST)+sizeof(ST))
     +2*limbs(maxdot)+4*limbs(sum_bits(t,1))+2*limbs(bitsB);
 }
 void reset(){x=initial;}
 bool step(unsigned c,SStats&st){
  U a=action[c];if(a==UINT64_MAX){++st.identities;return false;}auto&o=ops[a];State out;
  if(small&&o.fast){
   ++st.narrow_updates;std::vector<ST>v;v.reserve(o.A.size());U m=0;
   for(auto&q:o.A){int64_t z=q.r.dot64(x);if(z){m=std::max(m,abs64(z));v.push_back({q.i,z});}}
   U k=0;int sign=0;
   if(m)for(auto&q:v){W z=W(B64)*abs64(q.x);U a0=U(z/m),r=U(z%m);if(r>=m-r)++a0;if(!a0)continue;
    if(!sign)sign=q.x<0?-1:1;int64_t b=q.x<0?-int64_t(a0):int64_t(a0);v[k++]={q.i,sign<0?-b:b};
   }v.resize(size_t(k));out=fromsmall(n,std::move(v));
  }else{
   ++st.wide_updates;std::vector<BT>v;v.reserve(o.A.size());Big m=0;
   for(auto&q:o.A){Big z=q.r.dotbig(x);if(z!=0){m=std::max(m,mag(z));v.push_back({q.i,std::move(z)});}}
   U k=0;int sign=0;
   if(m!=0)for(U j=0;j<v.size();++j){
    Big a0=B*mag(v[j].x),q0,r0;mpz_tdiv_qr(q0.get_mpz_t(),r0.get_mpz_t(),a0.get_mpz_t(),m.get_mpz_t());
    if(2*r0>=m)++q0;if(q0==0)continue;
    if(!sign)sign=mpz_sgn(v[j].x.get_mpz_t());if(mpz_sgn(v[j].x.get_mpz_t())!=sign)q0=-q0;
    v[k].i=v[j].i;v[k].x=std::move(q0);++k;
   }v.resize(size_t(k));out=frombig(n,small,std::move(v));
  }
  if(State::compare(x,out)==0)return false;x=std::move(out);++st.changes;return true;
 }
};
struct Ticket{unsigned c;R v;};
struct Tickets{
 std::vector<Ticket>A;
 Tickets(Code&C){
  U k=C.uint_();if(!k||k>256)throw std::invalid_argument("SQA actual ticket support");
  std::vector<Big>V;C.M.reserve(V,k);C.M.reserve(A,k);Big total=0;int prev=-1;
  for(U j=0;j<k;++j){unsigned c=C.byte();Big z=C.uintbig();if(int(c)<=prev||z<=0)throw std::invalid_argument("SQA actual ticket");total+=z;V.push_back(std::move(z));A.push_back({c,{}});prev=c;}
  C.M.add(3*limbs(ubits(total)));R d=bigR(total);
  for(U j=0;j<k;++j)A[j].v=frozen_context::proper(divR(bigR(V[j]),d));
 }
 W named()const{return W(A.capacity())*sizeof(Ticket);}
};
struct Factor{Row f;Tickets r;};
struct Table{State key;Tickets r;};
struct Head{
 U si;bool factor=false,active=false,dirty=true;U dotbits=0;
 std::vector<Factor>F;std::vector<Table>T;std::array<R,256>P{};std::vector<uint8_t>wire;
 Head(Bytes b,U id,const Structure&S,Meter&M):si(id){
  Code C(b,M);unsigned tag=C.byte();U k=C.uint_();if(tag>1||!k||k>C.left)throw std::invalid_argument("SQA actual head tag/count");factor=tag==0;
  if(factor){M.reserve(F,k);for(U j=0;j<k;++j){
   Row r=row(C,S.n,S.B,S.small);if(!r.nnz)throw std::invalid_argument("SQA actual nonzero factor");dotbits=std::max(dotbits,r.dotbits);F.push_back({std::move(r),Tickets(C)});
  }}else{M.reserve(T,k);for(U j=0;j<k;++j){State x=gridstate(C,S.n,S.B,S.small);
   if(j&&State::compare(T.back().key,x)>=0)throw std::invalid_argument("SQA actual table order");T.push_back({std::move(x),Tickets(C)});
  }}
  C.finish();M.reserve(wire,b.n);wire.assign(b.p,b.p+b.n);
 }
 W named()const{
  W z=W(F.capacity())*sizeof(Factor)+W(T.capacity())*sizeof(Table)+wire.capacity();
  for(auto&q:F)z+=q.f.named()+q.r.named();for(auto&q:T)z+=q.key.named()+q.r.named();return z;
 }
 W scratch_bound()const{
  U e=sum_bits(sum_bits(dotbits,dotbits),ceil_log(F.size()));
  // Exact wide square/sum, magnitude, conversion quotient and wrapper
  // scratch; R32 output array retained in Head.
  return 6*limbs(e)+2*limbs(dotbits);
 }
 void prepare(const State&x,SStats&st){
  if(!dirty)return;dirty=false;active=false;P.fill(R{});++st.head_updates;
  if(!factor){
   auto j=std::lower_bound(T.begin(),T.end(),x,[](const Table&a,const State&b){return State::compare(a.key,b)<0;});
   if(j==T.end()||State::compare(j->key,x))return;
   active=true;for(auto&q:j->r.A)P[q.c]=q.v;return;
  }
  W total=0;Big sum=0;bool wide=false;
  for(auto&q:F){
   R e;
   if(q.f.fast){
    W a=abs64(q.f.dot64(x)),s=a*a;if(!s)continue;++st.narrow_energy;e=ki(s);
    if(!wide&&s<=~W(0)-total)total+=s;else{if(!wide){sum=big(total);wide=true;}sum+=big(s);}
   }else{
    Big a=q.f.dotbig(x);if(a==0)continue;++st.wide_energy;a*=a;e=bigR(a);
    if(!wide){sum=big(total);wide=true;}sum+=a;
   }
   for(auto&v:q.r.A)P[v.c]=kp(P[v.c],kt(e,v.v));
  }
  if(!wide&&!total)return;
  R z=wide?bigR(sum):ki(total);active=true;for(R&p:P)if(p.hi.m)p=frozen_context::proper(divR(p,z));
 }
};
// Static ICP1 old correction using positive weighted sums and complement.
// Actual selected old probabilities and actual target come from ONE same
// pre-byte observer. Correction wire decoded from actual old CP by Python.
static S subtract(S a,S b,bool up){
 if(cmpS(a,b)<=0)return{};if(!b.m)return a;
 if(a.e<b.e)throw std::logic_error("SQA aligned subtraction");
 U d=U(a.e-b.e),q=d>=64?0:b.m>>d;
 bool lost=d>=64?b.m!=0:d?((b.m&((U(1)<<d)-1))!=0):false;
 if(!up&&lost)++q;return ks(norm(W(a.m)-q,a.e,up));
}
static R complement(R p){S one=norm(W(1),0,false);return kr({subtract(one,p.hi,false),subtract(one,p.lo,true)});}
static R probability(R p,bool positive=false){
 p=frozen_context::proper(p);if(positive&&!p.lo.m)throw std::domain_error("SQA positive old target unresolved");return p;
}
struct Correction{
 std::vector<Ticket>A;std::array<R,256>weights;R minimum=ki(1),maximum=ki(1);
 Correction(Bytes b,Meter&M){
  weights.fill(ki(1));Code C(b,M);U k=C.uint_();if(k>256)throw std::invalid_argument("SQA actual correction support");
  M.reserve(A,k);Rat a=1,h=1;int prev=-1;
  for(U j=0;j<k;++j){unsigned c=C.byte();Big n=C.uintbig(),d=C.uintbig();
   if(int(c)<=prev||n<=0||d<=0)throw std::invalid_argument("SQA actual static positive correction");
   Rat v(n,d);v.canonicalize();a=std::min(a,v);h=std::max(h,v);
   // Not a probability: weights can be >1. Use general positive R32.
   R w=divR(bigR(n),bigR(d));A.push_back({c,w});weights[c]=w;prev=c;
  }C.finish();minimum=divR(bigR(a.get_num()),bigR(a.get_den()));maximum=divR(bigR(h.get_num()),bigR(h.get_den()));
 }
 R apply(unsigned y,R target,const R*selected)const{
  target=probability(target,true);if(A.empty())return target;
  R sum{},z{};for(U j=0;j<A.size();++j){R p=probability(selected[j]);sum=kp(sum,p);z=kp(z,kt(A[j].v,p));}
  if(A.size()<256)z=kp(z,complement(sum));
  if(cmpS(z.lo,minimum.lo)<0)z.lo=minimum.lo;if(cmpS(z.hi,maximum.hi)>0)z.hi=maximum.hi;
  z=kr(z);if(!z.lo.m)throw std::domain_error("SQA static normalization lower unresolved");
  return probability(divR(kt(target,weights[y]),z),true);
 }
 W named()const{return W(A.capacity())*sizeof(Ticket);}
};
struct PSlot{R box;U count=0;};
struct PInfo{U records=0,active=0,precision=0,coarse=0,capacity=0,coarsenings=0;};
static bool sameR(R a,R b){return a.lo.m==b.lo.m&&a.lo.e==b.lo.e&&a.hi.m==b.hi.m&&a.hi.e==b.hi.e;}
static U hashR(R p){
 return frozen_context::hash(p.lo.m^frozen_context::hash(U(p.lo.e))^frozen_context::hash(p.hi.m)^frozen_context::hash(U(p.hi.e)));
}
static S round_m(S x,U bits,bool up){
 if(!x.m||bits==64)return x;U k=64-bits,mask=(U(1)<<k)-1;W m=x.m&~mask;
 if(up&&(x.m&mask))m+=W(1)<<k;return ks(norm(m,x.e,up));
}
static R round_box(R p,U bits){return kr({round_m(p.lo,bits,false),round_m(p.hi,bits,true)});}
static R hull(R a,R b){return {cmpS(a.lo,b.lo)<=0?a.lo:b.lo,cmpS(a.hi,b.hi)>=0?a.hi:b.hi};}
struct Profile{
 PInfo st;std::vector<PSlot>A;R whole{};
 Profile(U slots,U records,U precision,Meter&M){
  M.reserve(A,slots);A.resize(size_t(slots));st.capacity=records;st.precision=precision;
 }
 static PSlot&slot(std::vector<PSlot>&A,R p){
  if(A.empty())throw std::logic_error("SQA empty profile hash");U m=A.size()-1,i=hashR(p)&m;
  for(U j=0;j<A.size();++j,i=(i+1)&m)if(!A[i].count||sameR(A[i].box,p))return A[i];
  throw std::logic_error("SQA full profile hash");
 }
 static void put(std::vector<PSlot>&A,R p,U n,U&size){
  auto&q=slot(A,p);if(!q.count){q.box=p;++size;}q.count=checked(W(q.count)+n);
 }
 void add(R p,std::vector<PSlot>&scratch,Meter&M){
  R one=ki(1);if(sameR(p,one))return;
  if(!st.capacity)throw std::logic_error("SQA no profile capacity");
  if(st.coarse){whole=st.active?hull(whole,p):p;++st.active;return;}
  for(;;){
   R q=round_box(p,st.precision);auto&x=slot(A,q);
   if(x.count||st.records<st.capacity){put(A,q,1,st.records);++st.active;return;}
   if(st.precision==1){
    whole=p;for(auto&z:A)if(z.count)whole=hull(whole,z.box);
    ++st.active;st.records=st.coarse=1;++st.coarsenings;return;
   }
   M.check();--st.precision;++st.coarsenings;std::fill(scratch.begin(),scratch.end(),PSlot{});
   U b=0;for(auto&z:A)if(z.count)put(scratch,round_box(z.box,st.precision),z.count,b);
   A.swap(scratch);st.records=b;
  }
 }
 W named()const{return W(A.capacity())*sizeof(PSlot);}
 void export_(PSlot*out,U n)const{
  if(n!=st.records||n&&!out)throw std::invalid_argument("SQA actual profile record extent");
  if(st.coarse){out[0]={whole,st.active};return;}U j=0;
  for(auto&x:A)if(x.count)out[j++]=x;if(j!=n)throw std::logic_error("SQA actual profile records");
 }
};
static_assert(sizeof(PSlot)==40&&sizeof(PInfo)==48);
struct Tick{U lo=0,mid=0,hi=0,negative=0;};
struct Sum{
 QI s=0;Big b=0;bool wide=false;
 void add(QI x){if(!wide){QI z;if(!__builtin_add_overflow(s,x,&z)){s=z;return;}b=signedbig(s);wide=true;}b+=signedbig(x);}
 Tick value()const{
  if(!wide){W q=s<0?W(-(s+1))+1:W(s);return{U(q),U(q>>64),0,U(s<0)};}
  Big z=mag(b);if(ubits(z)>192)throw std::overflow_error("SQA tick receipt extent");Tick q;U a[3]{};size_t n=0;
  mpz_export(a,&n,-1,sizeof(U),0,0,z.get_mpz_t());q.lo=a[0];q.mid=a[1];q.hi=a[2];q.negative=b<0;return q;
 }
};
struct Lane{
 U head=0,cpbytes=0;R reserve{},alpha{};bool off=false;
 std::pair<QI,QI>miss{};Sum lo,hi;std::pair<QI,QI>next{};
 U active=0,hits=0;
};
struct Receipt{
 U requested=0,events=0,docs=0,complete=0,reason=0,models=0,structures=0,heads=0,query_width=0;
 U named_prepare=0,named_runtime=0,named_observed=0,log_calls=0,log_hits=0;
 SStats work;
 double prepare_seconds=0,feed_seconds=0,old_correction_seconds=0,state_seconds=0,readout_seconds=0,score_seconds=0,total_seconds=0;
};
struct Result{Tick raw_lo,raw_hi;U cpbytes=0,active=0,hits=0;};
static_assert(sizeof(Tick)==32&&sizeof(Result)==88&&sizeof(Receipt)==224);
struct Batch{
 Meter M;Correction C;std::vector<Structure>S;std::vector<Head>H;std::vector<Lane>L;
 std::vector<U>O;std::vector<uint8_t>changed;std::vector<Profile>P;std::vector<PSlot>profile_scratch;std::vector<R>ratios;U d=0,N=0,pos=0;bool failed=false;W fixed_named=0;
 std::vector<frozen_context::LogSlot>LC;frozen_context::Score LS{};ScoreLog log;
 Receipt R0{};U runtime_cap=0;
 Batch(const void*const*cp,const U*size,U count,Bytes old,Bytes correction,const U*off,U nd,U n,U cap,unsigned bits,U log_entries,U profile_bytes,unsigned profile_precision,double seconds):
 M(cap,seconds),C(correction,M),N(n),log(bits,LC,LS){
  if(!count||!cp||!size||!off||nd==UINT64_MAX||bits<2||bits>55||off[0]||off[nd]!=n)throw std::invalid_argument("SQA batch source ABI");
  M.add(sizeof(Batch));M.reserve(O,nd+1);O.assign(off,off+nd+1);for(U k=0;k<nd;++k)if(O[k]>O[k+1])throw std::invalid_argument("SQA complete doc framing");
  M.reserve(S,count);M.reserve(H,count);M.reserve(L,count);M.reserve(LC,log_entries);LC.resize(size_t(log_entries));
  for(U k=0;k<count;++k){
   Code Z({static_cast<const uint8_t*>(cp[k]),size[k]},M);auto tag=Z.take(4);
   if(std::memcmp(tag.p,"SQA1",4)||!equal(Z.blob(),old))throw std::invalid_argument("SQA actual same old CP");
   Bytes s=Z.blob(),h=Z.blob();U i=0,j=0;
   for(;i<S.size();++i)if(equal(s,{S[i].wire.data(),U(S[i].wire.size())}))break;
   if(i==S.size())S.emplace_back(s,M);
   for(;j<H.size();++j)if(H[j].si==i&&equal(h,{H[j].wire.data(),U(H[j].wire.size())}))break;
   if(j==H.size())H.emplace_back(h,i,S[i],M);
   Big b=Z.uintbig(),a=Z.uintbig();Z.finish();if(b<=0)throw std::invalid_argument("SQA positive reserve gate");
   Big t=b+a;M.add(3*limbs(ubits(t)));R rt=bigR(t);Lane x;x.head=j;x.cpbytes=size[k];x.off=a==0;
   x.reserve=x.off?ki(1):probability(divR(bigR(b),rt),true);x.alpha=probability(divR(bigR(a),rt));x.miss=x.off?std::make_pair(QI(0),QI(0)):log.interval(x.reserve);L.push_back(std::move(x));
  }
  M.reserve(changed,S.size());changed.resize(S.size());
  R0.requested=N;R0.models=L.size();R0.structures=S.size();R0.heads=H.size();R0.query_width=C.A.size();
  fixed_named=base_fixed();W z=current_named();
  // Sum permanent capacities, per-structure worst live state, and MAX
  // transient scratch (structures/readouts processed serially).
  W scratch=0;for(auto&s:S){z-=s.x.named();z+=s.state_bound();scratch=std::max(scratch,s.scratch_bound());}
  for(auto&h:H)scratch=std::max(scratch,h.scratch_bound());
  // Directed score aggregate may require at most 192 bits (per-event
  // signed 128 tick, <2^64 events). Each lane has 2 accumulators.
  z+=W(L.capacity())*2*limbs(192);scratch+=6*limbs(192);z+=scratch;
  if(z>M.cap)throw std::length_error("SQA native finite logical runtime envelope");
  // Optional bounded ratio histograms, shared with all gate lanes of
  // the same exact (Structure,Head). Caller grants an actual byte budget;
  // each profile a half-full exact hash, one rebin scratch shared.
  if(profile_bytes){
   if(!profile_precision||profile_precision>64)throw std::invalid_argument("SQA actual profile precision");
   W fixed=W(H.size())*(sizeof(Profile)+sizeof(R));
   W room=std::min<W>(profile_bytes,std::min<W>(W(M.cap)-M.used,W(M.cap)-z));
   if(room<fixed)throw std::length_error("SQA actual profile metadata cap");
   W per=W(H.size()+1)*sizeof(PSlot);U slots=0,records=0;
   if(N){W m=(room-fixed)/per;if(m<2)throw std::length_error("SQA actual profile hull cap");
    U limit=checked(std::min<W>(m,W(N)*4));slots=U(1)<<(63-__builtin_clzll(limit));records=std::min<U>(N,slots/2);
    if(!records)throw std::length_error("SQA actual profile capacity");
   }
   M.reserve(P,H.size());M.reserve(ratios,H.size());ratios.resize(H.size());
   M.reserve(profile_scratch,slots);profile_scratch.resize(size_t(slots));
   for(U i=0;i<H.size();++i)P.emplace_back(slots,records,profile_precision,M);
   W extra=W(P.capacity())*sizeof(Profile)+W(ratios.capacity())*sizeof(R)+W(profile_scratch.capacity())*sizeof(PSlot);
   for(auto&p:P)extra+=p.named();if(extra>profile_bytes||extra>W(M.cap)-z)throw std::length_error("SQA actual profile layout cap");z+=extra;fixed_named+=extra;
  }else if(profile_precision)throw std::invalid_argument("SQA profile precision without budget");
  R0.named_prepare=checked(M.used);runtime_cap=checked(z);R0.named_runtime=runtime_cap;R0.named_observed=checked(current_named());R0.prepare_seconds=elapsed(M.start);
 }
 W base_fixed()const{
  W z=sizeof(Batch)+W(O.capacity())*sizeof(U)+changed.capacity()+W(S.capacity())*sizeof(Structure)+W(H.capacity())*sizeof(Head)+W(L.capacity())*sizeof(Lane)+W(LC.capacity())*sizeof(frozen_context::LogSlot)+C.named();
  for(auto&s:S)z+=s.named()-s.x.named();for(auto&h:H)z+=h.named();return z;
 }
 W current_named()const{W z=fixed_named;for(auto&s:S)z+=s.x.named();for(auto&l:L)z+=zalloc(l.lo.b)+zalloc(l.hi.b);return z;}
 void boundary(){
  // Empty docs count as completed independent frames. End at N also
  // closes last nonempty doc. Reset BEFORE scoring the next byte.
  while(d+1<O.size()&&pos==O[d+1]){++d;++R0.docs;}
  if(d+1<O.size()&&pos==O[d]){for(auto&s:S)s.reset();for(auto&h:H)h.dirty=true;}
 }
 void feed(U start,const uint8_t*raw,const R*old,const R*selected,U count,U q){
  if(failed||start!=pos||q!=C.A.size()||count>N-pos||count&&(!raw||!old||q&&!selected))throw std::invalid_argument("SQA actual ordered contiguous feed");
  auto begin=Clock::now();
  try{
   for(U k=0;k<count;++k){
    M.check();boundary();unsigned c=raw[k];auto t=Clock::now();R p=C.apply(c,old[k],q?selected+k*q:nullptr);R0.old_correction_seconds+=elapsed(t);
    t=Clock::now();for(auto&h:H)h.prepare(S[h.si].x,R0.work);R0.readout_seconds+=elapsed(t);
    t=Clock::now();
    if(!P.empty())for(U j=0;j<H.size();++j){auto&h=H[j];if(h.active){R r=h.P[c];ratios[j]=r.hi.m?divR(r,p):R{};P[j].add(ratios[j],profile_scratch,M);}}
    for(auto&l:L){auto&h=H[l.head];l.next={0,0};
     if(!l.off&&h.active){R r=h.P[c];if(!r.hi.m)l.next=l.miss;else l.next=log.interval(kp(l.reserve,kt(l.alpha,P.empty()?divR(r,p):ratios[l.head])));}
    }R0.score_seconds+=elapsed(t);
    // State updates publish only after all per-byte likelihoods exist.
    // Failure poisons entire batch; no later candidate may treat partial
    // state as the same complete trajectory. Prefix sums committed below.
    t=Clock::now();
    for(U i=0;i<S.size();++i)changed[i]=S[i].step(c,R0.work);
    for(auto&h:H)h.dirty=changed[h.si];
    R0.state_seconds+=elapsed(t);
    // No candidate accepted on any partial/refusal. Sum operation may
    // allocate on first wide transition; publish aggregate counts only
    // after all lanes (if failed, results explicitly not usable).
    for(auto&l:L){auto&h=H[l.head];l.lo.add(l.next.first);l.hi.add(l.next.second);if(!l.off&&h.active){++l.active;l.hits+=h.P[c].hi.m!=0;}}
    ++pos;R0.events=pos;
    W z=current_named();R0.named_observed=std::max(R0.named_observed,checked(z));if(z>runtime_cap)throw std::length_error("SQA measured native retained named cap");
   }
   if(pos==N)boundary();M.check();
  }catch(...){failed=true;R0.reason=2;R0.feed_seconds+=elapsed(begin);throw;}
  R0.feed_seconds+=elapsed(begin);
 }
 Receipt receipt(){
  R0.events=pos;R0.complete=!failed&&pos==N&&R0.docs+1==O.size();
  R0.log_calls=LS.log_calls;R0.log_hits=LS.log_hits;R0.total_seconds=elapsed(M.start);
  if(R0.complete){try{M.check();}catch(...){R0.complete=0;R0.reason=3;failed=true;}}
  return R0;
 }
};
static bool aligned(const void*p,U a){return reinterpret_cast<uintptr_t>(p)%a==0;}
extern "C" void*sqa_open(const void*const*cp,const U*lengths,U nc,const void*old,U oldn,const void*corr,U corrn,
 const U*offsets,U nd,U n,U cap,unsigned bits,U log_entries,U profile_bytes,unsigned profile_precision,double seconds,Receipt*out)noexcept{
 if(!out)return nullptr;try{
  auto p=std::make_unique<Batch>(cp,lengths,nc,Bytes{static_cast<const uint8_t*>(old),oldn},Bytes{static_cast<const uint8_t*>(corr),corrn},offsets,nd,n,cap,bits,log_entries,profile_bytes,profile_precision,seconds);
  if(!n)p->boundary();*out=p->receipt();return p.release();
 }catch(...){*out={};out->reason=1;return nullptr;}
}
extern "C" void sqa_close(void*p)noexcept{delete static_cast<Batch*>(p);}
extern "C" int sqa_feed(void*p,U start,const void*raw,const void*target,const void*queries,U count,U q,Receipt*out)noexcept{
 if(!p||!out)return 2;auto&B=*static_cast<Batch*>(p);
 try{
  if(q>256||W(count)*sizeof(R)>SIZE_MAX||W(count)*q*sizeof(R)>SIZE_MAX||count&&!aligned(target,alignof(R))||count&&q&&!aligned(queries,alignof(R)))throw std::invalid_argument("SQA aligned packed extent");
  B.feed(start,static_cast<const uint8_t*>(raw),static_cast<const R*>(target),static_cast<const R*>(queries),count,q);*out=B.receipt();return B.failed?1:0;
 }catch(...){B.failed=true;if(!B.R0.reason)B.R0.reason=2;*out=B.receipt();return 1;}
}
extern "C" int sqa_results(void*p,Result*out,U n,Receipt*r)noexcept{
 if(!p||!r)return 2;auto&B=*static_cast<Batch*>(p);*r=B.receipt();
 if(!r->complete||n!=B.L.size()||!out)return 1;
 try{for(U i=0;i<n;++i){auto&l=B.L[i];out[i]={l.lo.value(),l.hi.value(),l.cpbytes,l.active,l.hits};}return 0;}
 catch(...){r->complete=0;r->reason=4;return 1;}
}
extern "C" int sqa_profile_info(void*p,U lane,PInfo*out)noexcept{
 if(!p||!out)return 2;auto&B=*static_cast<Batch*>(p);
 try{if(!B.receipt().complete||lane>=B.L.size()||B.P.empty())return 1;*out=B.P[B.L[lane].head].st;return 0;}catch(...){return 1;}
}
extern "C" int sqa_profile_rows(void*p,U lane,PSlot*out,U n)noexcept{
 if(!p)return 2;auto&B=*static_cast<Batch*>(p);
 try{if(!B.receipt().complete||lane>=B.L.size()||B.P.empty())return 1;B.P[B.L[lane].head].export_(out,n);return 0;}catch(...){return 1;}
}
} // namespace sqa_native
