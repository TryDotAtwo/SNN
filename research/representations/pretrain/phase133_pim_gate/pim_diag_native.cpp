// Exact directed diagonal-invariant PIM1 scorer on one actual R32 source packet.
// PDI1 is a derived compiler packet, not an alternative model CP.
// Canonical PIM1 Model.read and exact diagonal-invariance proof in Python.
#include "sqa_native.cpp"
namespace pim_diag {
using namespace ncl_online;
using sqa_native::Meter;using sqa_native::Bytes;using sqa_native::Code;
using sqa_native::Sum;using sqa_native::Tick;using sqa_native::ubits;
using sqa_native::limbs;using sqa_native::mag;
using QI=frozen_context::QI;
using Vec=std::vector<Big>;
struct Limits{
 U bits,state,scratch;Meter&M;
 Limits(U b,U s,U x,Meter&m):bits(b),state(s),scratch(x),M(m){
  if(!bits||!scratch||bits>ULONG_MAX)throw std::invalid_argument("PIM actual limits");}
 void ck(const Big&v)const{if(ubits(v)>bits)throw std::length_error("PIM integer bound");}
 void pre(W x)const{if(x>bits)throw std::length_error("PIM pre-arithmetic bit bound");}
 Big add(const Big&a,const Big&b)const{
  ck(a);ck(b);if(a!=0&&b!=0&&mpz_sgn(a.get_mpz_t())==mpz_sgn(b.get_mpz_t()))pre(W(std::max(ubits(a),ubits(b)))+1);
  Big z=a+b;ck(z);return z;
 }
 Big sub(const Big&a,const Big&b)const{Big z=-b;return add(a,z);}
 Big mul(const Big&a,const Big&b)const{ck(a);ck(b);if(a==0||b==0)return 0;
  // Exact magnitude bound; multiplication by ±1 needs no extra bit.
  if(a!=1&&a!=-1&&b!=1&&b!=-1)pre(W(ubits(a))+ubits(b));
  Big z=a*b;ck(z);return z;}
 Big shl(const Big&a,U s)const{if(a==0)return 0;pre(W(ubits(a))+s);Big z=a<<s;ck(z);return z;}
 Big sum(const Vec&x)const{Big z=0;for(auto&a:x)z=add(z,a);return z;}
 Rat rat(const Big&a,const Big&b)const{ck(a);ck(b);if(b==0)throw std::logic_error("PIM rational zero denominator");Rat z(a,b);z.canonicalize();return z;}
 int cmp(const Rat&a,const Rat&b)const{
  Big x=a.get_num(),y=a.get_den(),u=b.get_num(),v=b.get_den(),g;
  if(y==v)return mpz_cmp(x.get_mpz_t(),u.get_mpz_t());
  mpz_gcd(g.get_mpz_t(),y.get_mpz_t(),v.get_mpz_t());
  Big l=mul(x,v/g),r=mul(u,y/g);return mpz_cmp(l.get_mpz_t(),r.get_mpz_t());
 }
 Rat midway(const Rat&a,const Rat&b)const{
  Big x=a.get_num(),y=a.get_den(),u=b.get_num(),v=b.get_den(),g;
  mpz_gcd(g.get_mpz_t(),y.get_mpz_t(),v.get_mpz_t());
  Big l=y/g,r=v/g;return rat(add(mul(x,r),mul(u,l)),shl(mul(y,r),1));
 }
 Rat dyad(S a)const{
  if(!a.m)return Rat(0);
  Big m=a.m;ck(m);
  if(a.e>=0)return rat(shl(m,U(a.e)),Big(1));
  U e=U(-(a.e+1))+1;U k=std::min<U>(e,__builtin_ctzll(a.m));
  m>>=k;e-=k;return rat(m,shl(Big(1),e));
 }
 W cell(U width)const{return sizeof(Big)+limbs(width);}
 W vbytes(U n,U width)const{return sizeof(Vec)+W(n)*cell(width);}
 void scratch_ck(W n)const{M.check();if(n>scratch)throw std::length_error("PIM named scratch cap");}
};
static bool toW(const Big&a,W&z){
 if(a<0||ubits(a)>128)return false;U q[2]{};size_t n=0;mpz_export(q,&n,-1,sizeof(U),0,0,a.get_mpz_t());z=W(q[0])+(W(q[1])<<64);return true;
}
static bool wm(W a,W b,W&z){if(a&&b>~W(0)/a)return false;z=a*b;return true;}
static bool wa(W a,W b,W&z){if(b>~W(0)-a)return false;z=a+b;return true;}
struct Entry{U i,j;Big v;};
struct Mat{
 U n=0,m=0;Big scale=1;std::vector<Entry>A;
 Mat()=default;
 Mat(Code&C,U n_,U m_,Big sc):n(n_),m(m_),scale(std::move(sc)){
  if(scale<=0)throw std::invalid_argument("PIM positive actual map scale");
  U k=C.uint_();if(k>C.left/3||W(k)>W(n)*m)throw std::invalid_argument("PIM diagonal matrix extent");
  C.M.reserve(A,k);U pi=0,pj=0;
  for(U a=0;a<k;++a){
   U i=C.uint_(),j=C.uint_();Big v=C.uintbig();
   if(i>=m||j>=n||v<=0||(a&&(i<pi||i==pi&&j<=pj)))throw std::invalid_argument("PIM diagonal matrix row order");
   A.push_back({i,j,std::move(v)});pi=i;pj=j;
  }
 }
 Vec apply(const Vec&x,Limits&L)const{
  Vec y(size_t(m),Big(0));
  for(auto&e:A)y[e.i]=L.add(y[e.i],L.mul(e.v,x[e.j]));
  return y;
 }
};
struct Action{
 U d=0;Mat J,Umap;bool custom=false;Vec sync;
 Big emin=0,emax=0;
};
struct Mode{
 U n=0;Big D,b,a,C;std::array<U,256>idx{};std::vector<Action>A;
 R reserve{},alpha{};std::pair<QI,QI>miss{};
};
static Vec readvec(Code&C,U n){
 if(n>C.left)throw std::invalid_argument("PIM actual vector extent");
 Vec x;C.M.reserve(x,n);
 for(U j=0;j<n;++j)x.push_back(C.uintbig());return x;
}
static void checkstate(const Vec&x,const Big&D){
 Big g=0,d=D+U((x.size()+1)/2);
 for(auto&a:x){if(a<0||a>d)throw std::invalid_argument("PIM actual diagonal state extent");mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),a.get_mpz_t());}
 if(g!=1)throw std::invalid_argument("PIM actual primitive nonzero density");
}
struct Grid{Vec R;std::vector<int8_t>sign;bool exact=true;};
struct Stats{
 U requested=0,events=0,docs=0,complete=0,reason=0,active=0,unknown=0,recovered=0,ambiguous=0;
 U narrow=0,wide=0,common_cell=0,crossing_cells=0,peak_states=0,peak_named_state=0,named_prepare=0,named_limit=0;
 U log_calls=0,log_hits=0,passive_skipped=0,state_admitted=0,scratch_admitted=0;
 Tick lo{},hi{};
 double seconds=0.;
};
static_assert(sizeof(Stats)==248);
struct Runner{
 Meter M;Limits L;std::vector<Mode>B;U initial_type=0,t=0;Vec initial;
 std::vector<Vec>states;bool unknown=false,passive_fixed=false;U occupied=0;
 std::vector<frozen_context::LogSlot>LC;frozen_context::Score LS{};frozen_context::Log log;Sum lo,hi;Stats st{};
 Runner(Bytes P,U cap,U bits,U state,U scratch,U log_entries,unsigned logbits,double seconds):
 M(cap,seconds),L(bits,state,scratch,M),log(logbits,LC,LS){
  M.add(sizeof(Runner));M.reserve(LC,log_entries);LC.resize(size_t(log_entries));
  Code C(P,M);auto z=C.take(4);if(std::memcmp(z.p,"PDI1",4))throw std::invalid_argument("PIM diagonal packet");
  U T=C.uint_();if(!T||T>C.left/4)throw std::invalid_argument("PIM actual typed packet");
  M.reserve(B,T);B.resize(size_t(T));
  for(auto&m:B){
   m.n=C.uint_();m.D=C.uintbig();m.b=C.uintbig();m.a=C.uintbig();m.C=C.uintbig();
   if(!m.n||m.n>SIZE_MAX/sizeof(Big)||m.D<=0||m.b<=0||m.C<=0)throw std::invalid_argument("PIM positive typed parameters");
   L.ck(m.D);L.ck(m.b);L.ck(m.a);L.ck(m.C);
   Big d=L.add(m.a,m.b);m.reserve=sqa_native::probability(divR(bigR(m.b),bigR(d)),true);m.alpha=sqa_native::probability(divR(bigR(m.a),bigR(d)));
   m.miss=m.a==0?std::make_pair(QI(0),QI(0)):log.interval(m.reserve);m.idx.fill(UINT64_MAX);
  }
  initial_type=C.uint_();if(initial_type>=T)throw std::invalid_argument("PIM initial type");
  initial=readvec(C,B[initial_type].n);checkstate(initial,B[initial_type].D);
  for(U i=0;i<T;++i){
   auto&m=B[i];U k=C.uint_();if(k>256)throw std::invalid_argument("PIM actual byte actions");
   M.reserve(m.A,k);int prev=-1;
   for(U j=0;j<k;++j){
    unsigned y=C.byte();Action a;a.d=C.uint_();
    if(int(y)<=prev||a.d>=T)throw std::invalid_argument("PIM causal route");
    auto&d=B[a.d];a.J=Mat(C,m.n,d.n,m.C);unsigned u=C.byte();if(u>1)throw std::invalid_argument("PIM shadow flag");
    a.custom=u;if(u){Big s=C.uintbig();a.Umap=Mat(C,m.n,d.n,std::move(s));}
    M.add(limbs(ubits(m.C))+2*limbs(ubits(m.C))); // copied scale and min/max effect
    unsigned s=C.byte();if(s>1)throw std::invalid_argument("PIM synchronizing flag");
    if(s){a.sync=readvec(C,d.n);checkstate(a.sync,d.D);}
    // Actual derived nonnegative output coefficients. Unknown
    // diagonal states have e in the min/max column-sum hull.
    M.add(W(m.n)*L.cell(bits));Vec sums(size_t(m.n),Big(0));
    for(auto&q:a.J.A){L.ck(q.v);sums[q.j]=L.add(sums[q.j],q.v);}
    a.emin=*std::min_element(sums.begin(),sums.end());a.emax=*std::max_element(sums.begin(),sums.end());
    if(a.emax>m.C)throw std::invalid_argument("PIM actual positive subeffect");
    for(auto&q:a.Umap.A)L.ck(q.v);
    m.idx[y]=m.A.size();m.A.push_back(std::move(a));prev=y;
   }
  }
  C.finish();
  // The caller's state budget is an upper cap, not a mandatory
  // reservation. Actual parser capacities M.used now known. Preserve
  // fixed scratch and score tick storage, assign all admissible
  // remainder to state up to the caller's actual requested maximum.
  W fixed=M.used+scratch+6*limbs(192);
  if(fixed>=cap)throw std::length_error("PIM actual preparation/scratch/tick cap");
  U room=checked(W(cap)-fixed);
  L.state=state?std::min(state,room):room;
  st.named_prepare=checked(M.used);st.named_limit=cap;
  st.state_admitted=L.state;st.scratch_admitted=L.scratch;reset();
 }
 W statebytes(U t)const{
  const auto&m=B[t];Big v=m.D+U((m.n+1)/2);
  return L.vbytes(m.n,ubits(v));
 }
 W inner(const Vec&z)const{W v=W(z.capacity())*sizeof(Big);for(auto&x:z)v+=sqa_native::zalloc(x);return v;}
 void reset(){
  std::vector<Vec>().swap(states);unknown=true;passive_fixed=false;occupied=0;t=initial_type;
  try{
   if(statebytes(t)<=L.state){Vec z=initial;W bytes=0;admit(states,std::move(z),t,bytes);unknown=false;occupied=checked(bytes);}
  }catch(const std::length_error&){M.check();std::vector<Vec>().swap(states);}
   catch(const std::bad_alloc&){M.check();std::vector<Vec>().swap(states);}
  st.peak_states=std::max<U>(st.peak_states,states.size());
 }
 void admit(std::vector<Vec>&out,Vec&&z,U d,W&bytes){
  if(std::find(out.begin(),out.end(),z)!=out.end())return;
  W need=inner(z);
  if(W(occupied)+bytes+need>L.state)throw std::length_error("PIM old/new named states cap");
  if(out.size()==out.capacity()){
   W newcap=W(out.size())+1,oldcap=W(out.capacity())*sizeof(Vec);
   if(newcap>SIZE_MAX/sizeof(Vec)||W(occupied)+bytes+newcap*sizeof(Vec)+need>L.state)throw std::length_error("PIM overlapping outer state allocation");
   out.reserve(size_t(newcap));bytes=bytes-oldcap+W(out.capacity())*sizeof(Vec);
  }
  if(W(occupied)+bytes+need>L.state)throw std::length_error("PIM actual outer capacity");
  out.push_back(std::move(z));bytes+=need;st.peak_named_state=std::max(st.peak_named_state,checked(W(occupied)+bytes));
 }
 Vec shadow(const Mode&m,const Action*a,U d,const Vec&x){
  if(a&&a->custom)return a->Umap.apply(x,L);
  U n=B[d].n;if(n==m.n)return x;
  Vec v(size_t(n),Big(0));for(U j=0;j<std::min(n,m.n);++j)v[j]=x[j];
  for(U j=n;j<m.n;++j)v[0]=L.add(v[0],x[j]);return v;
 }
 bool raw_narrow(const Vec&A,const Vec&C,const Rat&p,const Big&D,Grid&g){
  W n,d,k;if(!toW(p.get_num(),n)||!toW(p.get_den(),d)||!toW(D,k))return false;
  // If contract is below 128, checked wide path remains authoritative.
  if(L.bits<128)return false;
  std::vector<W>Y(A.size());W t0=0;
  for(U i=0;i<A.size();++i){W a,b,c,e,z;if(!toW(A[i],a)||!toW(C[i],b)||!wm(a,n,c)||!wm(b,d,e)||!wa(c,e,z)||!wa(t0,z,t0))return false;Y[i]=z;}
  if(!t0)throw std::logic_error("PIM actual positive norm");
  for(U i=0;i<A.size();++i){W z;if(!wm(k,Y[i],z))return false;W q=z/t0,r=z%t0;
   bool up=r>=t0-r;if(up){if(q==~W(0))return false;++q;}
   g.R[i]=big(q);g.sign[i]=r?(up?-1:1):0;g.exact&=r==0;
  }
  return true;
 }
 Grid rawgrid(const Vec&A,const Vec&C,const Rat&p,const Big&D){
  Grid g;g.R.resize(A.size());g.sign.resize(A.size());
  if(raw_narrow(A,C,p,D,g)){++st.narrow;return g;}
  ++st.wide;g.exact=true;Big n=p.get_num(),d=p.get_den();Vec Y(A.size());Big t0=0;
  for(U i=0;i<A.size();++i){Y[i]=L.add(L.mul(A[i],n),L.mul(C[i],d));t0=L.add(t0,Y[i]);}
  if(t0<=0)throw std::logic_error("PIM actual positive norm");
  for(U i=0;i<A.size();++i){
   Big z=L.mul(D,Y[i]),q,r;mpz_tdiv_qr(q.get_mpz_t(),r.get_mpz_t(),z.get_mpz_t(),t0.get_mpz_t());
   bool up=r>=t0-r;if(up)q=L.add(q,Big(1));
   g.R[i]=std::move(q);g.sign[i]=r!=0?(up?-1:1):0;g.exact&=r==0;
  }return g;
 }
 Vec canon(Vec R,bool exact,const Big&D){
  if(!exact){Big shift=U((R.size()+1)/2);for(auto&x:R)x=L.add(x,shift);}
  Big g=0;for(auto&x:R)mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),x.get_mpz_t());
  if(g==0)throw std::logic_error("PIM positive diagonal grid");
  for(auto&x:R)x/=g;checkstate(R,D);return R;
 }
 bool root(const Vec&A,const Vec&C,const Big&ta,const Big&tb,U i,const Big&twod,const Big&q,Rat&v){
  Big den=L.sub(L.mul(twod,A[i]),L.mul(q,ta));
  if(den==0)return false;
  Big num=L.sub(L.mul(q,tb),L.mul(twod,C[i]));v=L.rat(num,den);return true;
 }
 void successors(const Vec&A,const Vec&C,Rat p,Rat q,U d,std::vector<Vec>&out,W&bytes,W base_scratch){
  auto&D=B[d].D;Grid x=rawgrid(A,C,p,D);
  if(p==q){admit(out,canon(std::move(x.R),x.exact,D),d,bytes);return;}
  Grid y=rawgrid(A,C,q,D);
  if(x.R==y.R){
   ++st.common_cell;
   if(x.exact&&y.exact){admit(out,canon(std::move(x.R),true,D),d,bytes);return;}
   // Any coordinate with identical nonzero residual sign never
   // equals its lattice integer on this interval. Otherwise one
   // varying coordinate's unique integer root tests exact exception.
   bool noexact=false;U i0=UINT64_MAX;
   for(U i=0;i<x.R.size();++i){if(x.sign[i]&&x.sign[i]==y.sign[i])noexact=true;if(x.sign[i]!=y.sign[i])i0=i;}
   if(!noexact&&i0!=UINT64_MAX){
    Big ta=L.sum(A),tb=L.sum(C);Rat z;
    if(root(A,C,ta,tb,i0,D,x.R[i0],z)&&L.cmp(z,p)>=0&&L.cmp(z,q)<=0){
     Grid v=rawgrid(A,C,z,D);if(v.exact)admit(out,canon(std::move(v.R),true,D),d,bytes);
    }
   }
   // Nonconstant or nonintegral coordinates imply an inexact point.
   admit(out,canon(std::move(x.R),false,D),d,bytes);return;
  }
  ++st.crossing_cells;
  U vary=0;W count=2;
  for(U i=0;i<x.R.size();++i)if(x.R[i]!=y.R[i]){
   Big z=mag(x.R[i]-y.R[i]);if(!mpz_fits_ulong_p(z.get_mpz_t()))throw std::length_error("PIM actual crossing extent");
   count+=W(z.get_ui())+2;vary=i;
  }
  {Big z=mag(x.R[vary]-y.R[vary]);count+=W(z.get_ui())+2;}
  W each=sizeof(Rat)+2*limbs(L.bits);
  if(count>SIZE_MAX/sizeof(Rat)||count&&each>(~W(0)-base_scratch)/count)throw std::length_error("PIM crossing storage");
  L.scratch_ck(base_scratch+count*each);
  std::vector<Rat>P;P.reserve(size_t(count));P.push_back(p);P.push_back(q);Big ta=L.sum(A),tb=L.sum(C),D2=L.shl(D,1);
  auto scan=[&](U i,bool integer){
   Big a=std::min(x.R[i],y.R[i])-1,b=std::max(x.R[i],y.R[i]);
   for(Big v=a;v<=b;++v){M.check();Big z=L.shl(v,1);if(!integer)z=L.add(z,Big(1));Rat r;
    if(root(A,C,ta,tb,i,D2,z,r)&&L.cmp(r,p)>=0&&L.cmp(r,q)<=0)P.push_back(std::move(r));
   }
  };
  for(U i=0;i<x.R.size();++i)if(x.R[i]!=y.R[i])scan(i,false);
  scan(vary,true);std::sort(P.begin(),P.end(),[&](const Rat&a,const Rat&b){return L.cmp(a,b)<0;});P.erase(std::unique(P.begin(),P.end()),P.end());
  auto one=[&](const Rat&r){M.check();Grid z=rawgrid(A,C,r,D);admit(out,canon(std::move(z.R),z.exact,D),d,bytes);};
  for(auto&r:P)one(r);for(U j=1;j<P.size();++j)one(L.midway(P[j-1],P[j]));
 }
 R semantic(const Mode&m,const Action*a){
  if(!a||a->J.A.empty())return R{};
  R den=bigR(m.C);return sqa_native::probability(R{divR(bigR(a->emin),den).lo,divR(bigR(a->emax),den).hi});
 }
 void step(unsigned y,const R*old){
  M.check();Mode&m=B[t];U idx=m.idx[y];const Action*a=idx==UINT64_MAX?nullptr:&m.A[idx];U d=a?a->d:t;
  bool hit=m.a!=0&&a&&!a->J.A.empty();
  bool passive=!hit&&d==t&&(!a||!a->custom);
  if(passive&&passive_fixed){
   // Previously evaluated this exact default identity-shadow Q on
   // every current state, and proved the entire set unchanged.
   // No assumption of general grid idempotence.
   lo.add(m.miss.first);hi.add(m.miss.second);++st.events;++st.passive_skipped;
   st.ambiguous+=states.size()>1;return;
  }
  R p{},e=hit?semantic(m,a):R{};
  if(hit)p=sqa_native::probability(*old,true);
  std::vector<Vec>out;W bytes=0;bool next_unknown=true;
  try{
   if(!unknown){
    // All named simultaneous state vectors plus exact map/grid
    // scratch; GMP implementation internals under hard process AS.
    W base=2*L.vbytes(m.n,L.bits)+9*L.vbytes(B[d].n,L.bits)+W(B[d].n)*2+20*limbs(L.bits);
    L.scratch_ck(base);Rat l=1,h=1;if(hit){l=L.dyad(p.lo);h=L.dyad(p.hi);}
    Rat elo=0,ehi=0;bool first=true;
    for(auto&X:states){
     Vec S0=shadow(m,a,d,X),J;
     if(hit){
      J=a->J.apply(X,L);Rat v=L.rat(L.sum(J),L.mul(m.C,L.sum(X)));
      if(first){elo=ehi=v;first=false;}else{if(L.cmp(v,elo)<0)elo=v;if(L.cmp(v,ehi)>0)ehi=v;}
      Big b=L.mul(m.b,m.C),g=L.mul(m.a,a->custom?a->Umap.scale:Big(1));
      for(auto&v:S0)v=L.mul(v,b);for(auto&v:J)v=L.mul(v,g);
     }else J.assign(size_t(B[d].n),Big(0));
     successors(S0,J,l,h,d,out,bytes,base);
    }
    if(hit){R a0=divR(bigR(elo.get_num()),bigR(elo.get_den())),b0=divR(bigR(ehi.get_num()),bigR(ehi.get_den()));e=sqa_native::probability(R{a0.lo,b0.hi});}
    next_unknown=false;
   }
  }catch(const std::length_error&){M.check();std::vector<Vec>().swap(out);bytes=0;}
   catch(const std::bad_alloc&){M.check();std::vector<Vec>().swap(out);bytes=0;}
  if(next_unknown){
   // Actual diagonal common-ray certificate compiled from all
   // possible columns, or unique dimension-one density.
   try{
    if(B[d].n==1){admit(out,Vec{Big(1)},d,bytes);next_unknown=false;}
    else if(a&&!a->sync.empty()){Vec z=a->sync;admit(out,std::move(z),d,bytes);next_unknown=false;}
   }catch(const std::length_error&){M.check();std::vector<Vec>().swap(out);bytes=0;}
    catch(const std::bad_alloc&){M.check();std::vector<Vec>().swap(out);bytes=0;}
   if(!next_unknown)++st.recovered;
  }
  std::pair<QI,QI>z={0,0};
  if(m.a!=0)z=hit?log.interval(kp(m.reserve,kt(m.alpha,divR(e,p)))):m.miss;
  lo.add(z.first);hi.add(z.second);
  passive_fixed=passive&&!unknown&&!next_unknown&&states==out;
  states.swap(out);occupied=checked(bytes);unknown=next_unknown;t=d;
  ++st.events;st.active+=hit;st.unknown+=unknown;st.ambiguous+=!unknown&&states.size()>1;
  st.peak_states=std::max<U>(st.peak_states,states.size());
 }
 void finish(){st.lo=lo.value();st.hi=hi.value();st.log_calls=LS.log_calls;st.log_hits=LS.log_hits;st.seconds=elapsed(M.start);}
};
extern "C" int pim_diag_score(const void*packet,U pn,const void*raw,U N,const void*targets,const U*O,U D,U memory,U bits,U state,U scratch,unsigned logbits,U log_entries,double seconds,Stats*out)noexcept{
 if(!out)return 2;*out={};out->requested=N;
 try{
  if(!packet||!O||D==UINT64_MAX||O[0]||O[D]!=N||N&&(!raw||!targets)||W(N)*sizeof(R)>SIZE_MAX||!sqa_native::aligned(targets,alignof(R))||logbits<2||logbits>55)throw std::invalid_argument("PIM actual packet/framing ABI");
  for(U j=0;j<D;++j)if(O[j]>O[j+1])throw std::invalid_argument("PIM ordered framing");
  Runner A({static_cast<const uint8_t*>(packet),pn},memory,bits,state,scratch,log_entries,logbits,seconds);A.st.requested=N;
  const auto*x=static_cast<const uint8_t*>(raw);const auto*p=static_cast<const R*>(targets);
  try{
   for(U j=0;j<D;++j){A.M.check();A.reset();for(U i=O[j];i<O[j+1];++i)A.step(x[i],p+i);++A.st.docs;}
   A.M.check();A.st.complete=1;
  }catch(...){A.st.reason=2;}
  A.finish();*out=A.st;return A.st.complete?0:1;
 }catch(...){out->reason=1;return 1;}
}
} // namespace pim_diag
