// Directed whole-alphabet neutral emission + arbitrary finite transition bank.
// Source-only: same old DGR R32 set/CDF packet, no old observer or raw loader.
#include "ncl_online.cpp"
#include "proper_gate_gc.hpp"
namespace broad_channel {
using namespace ncl_online;using R32=R;using Scalar=S;using QI=frozen_context::QI;
using proper_gate_gc::sub_pos;
struct Input{
 const uint8_t*raw;U N;const U*off;U docs,skip;
 const R*mass;const R*left;const R*prior;const R*cuts;U K;
 const U*mask;const uint32_t*route;U routes,emission;
 const uint32_t*route_map;U route_map_n;
}; // emission 0 fair binary set; 1 monotone group CDF; 2 actual unary packet
struct Cell{U src,dst,slot;};
struct Edge{U src,dst,slot;R p;};
struct Tick{U lo,hi,negative;};
struct Score{Tick lo{},hi{};U finite_lo=1,finite_hi=1;};
struct Stats{
 U requested=0,events=0,transitions=0,docs=0,complete=0,reason=0,named=0,
  emission_evals=0,matrix_edges=0,count_updates=0,models=0,states=0,slots=0,
  count_complete=0,reward_updates=0,forced_events=0,max_unforced=0;
 double prepare_seconds=0,scan_seconds=0,seconds=0;
};
static_assert(sizeof(Input)==128&&sizeof(Cell)==24&&sizeof(Edge)==56&&sizeof(Tick)==24&&sizeof(Score)==64&&sizeof(Stats)==160&&sizeof(R)==32);
static U addU(U a,U b=1){return checked(W(a)+b);}
static S minimum(S a,S b){return cmpS(a,b)<=0?a:b;}
static S maximum(S a,S b){return cmpS(a,b)>=0?a:b;}
static R complement(R a,R b){return kr({sub_pos(a.lo,b.hi,false),sub_pos(a.hi,b.lo,true)});}
static R restrict_hi(R a,R bound){
 if(cmpS(a.lo,bound.hi)>0)throw std::logic_error("broad emission bound");
 a.hi=minimum(a.hi,bound.hi);return kr(a);
}
static R sum(const R*x,U n){R z{};for(U i=0;i<n;i++)z=kp(z,x[i]);return z;}
static bool contains_one(R x){S a=one().lo;return cmpS(x.lo,a)<=0&&cmpS(x.hi,a)>=0;}
static Tick tick(QI x){W z=x<0?W(-(x+1))+1:W(x);return{U(z),U(z>>64),U(x<0)};}
static void addQI(QI&z,QI v){QI q;if(__builtin_add_overflow(z,v,&q))throw std::length_error("broad directed log tick extent");z=q;}
static bool aligned(const void*x,size_t a){return x&&reinterpret_cast<uintptr_t>(x)%a==0;}
struct Law{
 const Input&x;Clock::time_point start;double budget;Stats&S;
 Law(const Input&i,double sec,Stats&s):x(i),start(Clock::now()),budget(sec),S(s){
  if(!std::isfinite(sec)||sec<=0||!x.K||x.K>SIZE_MAX/sizeof(R)||!x.routes||x.routes>UINT32_MAX||x.docs==UINT64_MAX||
     (!x.raw&&x.N)||!aligned(x.off,alignof(U))||!aligned(x.prior,alignof(R))||x.emission>2||
     x.N&&!aligned(x.mass,alignof(R))||x.routes>1&&!aligned(x.route,alignof(uint32_t))||
     x.route&&!aligned(x.route,alignof(uint32_t))||x.route_map_n&&(!x.route||!aligned(x.route_map,alignof(uint32_t)))||!x.route_map_n&&x.route_map||x.off[0]||x.off[x.docs]!=x.N)
   throw std::invalid_argument("broad complete source ABI");
  if(x.emission==0){
   if(x.K!=2||!aligned(x.mask,alignof(U)))throw std::invalid_argument("broad fair binary channel");
   U z=0;for(U j=0;j<4;j++)z+=__builtin_popcountll(x.mask[j]);
   if(!z||z==256)throw std::invalid_argument("broad proper alphabet subset");
   R h=kd(ki(1),2);for(U j=0;j<2;j++){
    R p=kr(x.prior[j]);if(cmpS(p.lo,h.lo)||cmpS(p.hi,h.hi))throw std::invalid_argument("broad fair prior");
   }
  }else if(x.emission==1){
   if(x.N&&!aligned(x.left,alignof(R))||!aligned(x.cuts,alignof(R)))throw std::invalid_argument("broad actual group cumulative packet");
   for(U j=0;j<=x.K;j++){check();(void)frozen_context::proper(x.cuts[j]);}
  }else if(W(x.N)*x.K>SIZE_MAX/sizeof(R))throw std::length_error("broad actual unary packet extent");
  if(x.N>SIZE_MAX/sizeof(R)||x.docs+1>SIZE_MAX/sizeof(U)||x.route_map_n>SIZE_MAX/sizeof(uint32_t))throw std::length_error("broad old packet extent");
  for(U d=0;d<x.docs;d++){check();if(x.off[d]>x.off[d+1])throw std::invalid_argument("broad document framing");}
  R a{};for(U j=0;j<x.K;j++){check();R p=frozen_context::proper(x.prior[j]);if(!p.lo.m)throw std::invalid_argument("broad positive neutral prior");a=kp(a,p);}
  if(!contains_one(a))throw std::invalid_argument("broad neutral prior mass");
  S.requested=x.N;S.states=x.K;
 }
 void check()const{frozen_context::timecheck(start,budget);}
 U route(U t)const{U r=x.route?x.route[t]:0;if(x.route_map_n){if(r>=x.route_map_n)throw std::invalid_argument("broad actual public leaf ID");r=x.route_map[r];}if(r>=x.routes)throw std::invalid_argument("broad actual causal route ID");return r;}
 U first(U d)const{return x.off[d]+std::min(x.skip,x.off[d+1]-x.off[d]);}
 bool in_group(U t)const{return (x.mask[x.raw[t]>>6]>>(x.raw[t]&63))&1;}
 void weights(U t,R*w){
  check();S.emission_evals=addU(S.emission_evals);
  if(x.emission==0){
   R q=frozen_context::proper(x.mass[t]);bool in=in_group(t);R g=in?q:complement(one(),q);
   if(!g.hi.m)throw std::domain_error("broad observed group positive");
   Scalar one0=one().lo,two=ki(2).lo;
   Scalar l=minimum(two,quo(one0,g.hi,false));
   Scalar h=g.lo.m?minimum(two,quo(one0,g.lo,true)):two;
   R match=kr({maximum(l,one0),maximum(h,one0)});
   R other=complement(ki(2),match);w[in?0:1]=match;w[in?1:0]=other;
  }else if(x.emission==1){
   R a=frozen_context::proper(x.left[t]),p=frozen_context::proper(x.mass[t]);
   if(!p.hi.m)throw std::domain_error("broad observed group mass");
   R b=frozen_context::proper(kp(a,p));
   for(U j=0;j<x.K;j++){
    check();R l=frozen_context::proper(x.cuts[j]),h=frozen_context::proper(x.cuts[j+1]);
    R pi=x.prior[j],mx=divR(one(),pi);
    // Two exact geometric cases avoid cancellation when boundaries
    // provably contain the complete target group or a complete bin.
    if(cmpS(a.lo,l.hi)>=0&&cmpS(b.hi,h.lo)<=0)w[j]=mx;
    else if(p.lo.m&&cmpS(a.hi,l.lo)<=0&&cmpS(b.lo,h.hi)>=0)w[j]=restrict_hi(divR(one(),p),mx);
    else{
     R o=kr({sub_pos(minimum(b.lo,h.lo),maximum(a.hi,l.hi),false),
             sub_pos(minimum(b.hi,h.hi),maximum(a.lo,l.lo),true)});
     R den=kt(p,pi);Scalar low=quo(o.lo,den.hi,false);
     Scalar high=den.lo.m?minimum(mx.hi,quo(o.hi,den.lo,true)):mx.hi;
     w[j]=kr({low,high});
    }
   }
  }else{
   // Arbitrary proper finite transport supplied by the independently
   // decoded exact channel. No claim this full unary packet is cheap.
   for(U j=0;j<x.K;j++){check();w[j]=restrict_hi(kr(x.mass[t*x.K+j]),divR(one(),x.prior[j]));}
  }
 }
 U forced(const R*w){U z=UINT64_MAX;for(U j=0;j<x.K;j++)if(w[j].hi.m){if(z!=UINT64_MAX)return UINT64_MAX;z=j;}return z;}
 U neutral(R*w,R*p){
  U z=forced(w);if(z!=UINT64_MAX){
   // Genuine one-point likelihood support: proper neutral mixture
   // forces posterior=delta_z and w_z=1/pi_z exactly.
   w[z]=divR(one(),x.prior[z]);std::fill_n(p,x.K,R{});p[z]=one();
  }else for(U j=0;j<x.K;j++)p[j]=kt(x.prior[j],w[j]);return z;
 }
};
template<class T>static W payload(const std::vector<T>&v){return W(v.capacity())*sizeof(T);}
static void room(W z,U cap){if(z>cap||z>SIZE_MAX)throw std::length_error("broad actual native working payload");}
static void fail(Stats&s,const Law*L,Clock::time_point t,U r){s.reason=r;s.complete=0;s.seconds=elapsed(t);}
}
extern "C" int broad_neutral(const broad_channel::Input*in,const uint64_t*coff,const broad_channel::Cell*C0,uint64_t nc,
 broad_channel::R32*occupancy,broad_channel::R32*counts,uint64_t slots,uint64_t cap,double sec,broad_channel::Stats*out){
 using namespace broad_channel;using namespace ncl_online;
 if(!out)return 1;broad_channel::Stats S;auto t=Clock::now();
 try{
  if(!in||!cap||!aligned(occupancy,alignof(R))||slots&&!aligned(counts,alignof(R))||nc&&!aligned(C0,alignof(Cell)))throw std::invalid_argument("broad neutral packet");
  Law L(*in,sec,S);const auto&x=*in;U K=x.K;
  if(!aligned(coff,alignof(U))||coff[0]||coff[x.routes]!=nc||nc>SIZE_MAX/sizeof(Cell)||slots>SIZE_MAX/sizeof(R))throw std::invalid_argument("broad neutral cell offsets");
  for(U r=0;r<x.routes;r++){
   L.check();if(coff[r]>coff[r+1])throw std::invalid_argument("broad neutral cell ordering");
   for(U e=coff[r];e<coff[r+1];e++){L.check();auto c=C0[e];if(c.src>=K||c.dst>=K||c.slot>=slots)throw std::invalid_argument("broad neutral actual cell");}
  }
  room(W(3)*K*sizeof(R),cap);std::vector<R>w(K),a(K),b(K);
  W named=payload(w)+payload(a)+payload(b);room(named,cap);S.named=checked(named);S.slots=slots;
  std::fill_n(occupancy,K,R{});if(slots)std::fill_n(counts,slots,R{});
  S.prepare_seconds=elapsed(t);auto q=Clock::now();
  for(U d=0;d<x.docs;d++){
   L.check();U first=L.first(d),run=0;
   for(U i=first;i<x.off[d+1];i++){
    L.weights(i,w.data());U z=L.neutral(w.data(),b.data());U r=L.route(i);
    if(z!=UINT64_MAX){S.forced_events=addU(S.forced_events);run=0;}else{run=addU(run);S.max_unforced=std::max(S.max_unforced,run);}
    for(U j=0;j<K;j++)occupancy[j]=kp(occupancy[j],b[j]);
    if(i!=first){
     for(U e=coff[r];e<coff[r+1];e++){L.check();auto c=C0[e];counts[c.slot]=kp(counts[c.slot],kt(a[c.src],b[c.dst]));S.count_updates=addU(S.count_updates);}
     S.transitions=addU(S.transitions);
    }
    a.swap(b);S.events=addU(S.events);
   }S.docs=addU(S.docs);
  }
  L.check();frozen_context::timecheck(t,sec);S.scan_seconds=elapsed(q);S.count_complete=S.complete=1;
 }catch(const std::length_error&){S.reason=2;}catch(const std::bad_alloc&){S.reason=2;}catch(...){S.reason=1;}
 S.seconds=elapsed(t);*out=S;return 0;
}
extern "C" int broad_score(const broad_channel::Input*in,const uint64_t*off,const broad_channel::Edge*E,uint64_t ne,
 const uint8_t*modes,uint64_t models,broad_channel::Score*result,uint64_t count_lane,broad_channel::R32*counts,uint64_t slots,
 uint64_t cap,unsigned bits,double sec,broad_channel::Stats*out){
 using namespace broad_channel;using namespace ncl_online;
 if(!out)return 1;broad_channel::Stats S;auto t=Clock::now();
 try{
  if(!in||!models||!cap||!modes||!aligned(result,alignof(Score))||!aligned(off,alignof(U))||ne&&!aligned(E,alignof(Edge))||
     bits<2||bits>55||slots&&(count_lane>=models||!aligned(counts,alignof(R))))throw std::invalid_argument("broad actual candidate packet");
  Law L(*in,sec,S);const auto&x=*in;U K=x.K;
  W MK=W(models)*K,MR=W(models)*x.routes,SK=W(slots)*K;
  if(MK>SIZE_MAX/sizeof(R)||MR>=SIZE_MAX/sizeof(U)||SK>SIZE_MAX/sizeof(R)||ne>SIZE_MAX/sizeof(Edge)||off[0]||off[U(MR)]!=ne)
   throw std::length_error("broad candidate extents");
  W base=(W(K)*3+2*MK+2*SK+models)*sizeof(R)+W(models)*(2*sizeof(QI)+2*sizeof(uint8_t));
  room(base,cap);std::vector<R>w(K),u(K),rows(K),a(static_cast<size_t>(MK)),b(static_cast<size_t>(MK)),A(static_cast<size_t>(SK)),B(static_cast<size_t>(SK)),prod(models);
  std::vector<QI>lo(models),hi(models);std::vector<uint8_t>fl(models,1),fh(models,1);
  W named=payload(w)+payload(u)+payload(rows)+payload(a)+payload(b)+payload(A)+payload(B)+payload(prod)+payload(lo)+payload(hi)+payload(fl)+payload(fh);
  room(named,cap);S.named=checked(named);S.slots=slots;S.models=models;
  for(U m=0;m<models;m++){
   if(modes[m]>2||modes[m]==2&&x.emission!=0||slots&&m==count_lane&&modes[m])throw std::invalid_argument("broad actual coupled/detached/hard mode");
   for(U r=0;r<x.routes;r++){
    L.check();U k=m*x.routes+r;if(off[k]>off[k+1])throw std::invalid_argument("broad actual matrix offsets");
    std::fill(rows.begin(),rows.end(),R{});
    for(U e=off[k];e<off[k+1];e++){
     L.check();auto v=E[e];if(v.src>=K||v.dst>=K||slots&&m==count_lane&&v.slot!=UINT64_MAX&&v.slot>=slots)throw std::invalid_argument("broad actual transition edge");
     rows[v.src]=kp(rows[v.src],frozen_context::proper(v.p));
    }
    for(auto&v:rows)if(!contains_one(v))throw std::invalid_argument("broad proper decoded row enclosure");
   }
  }
  if(slots)std::fill_n(counts,slots,R{});S.count_complete=1;std::vector<frozen_context::LogSlot>empty;
  frozen_context::Score tele;frozen_context::Log log(bits,empty,tele);
  S.prepare_seconds=elapsed(t);auto q=Clock::now();
  auto reset_state=[&](U m,U i){
   if(modes[m]==2){std::fill_n(a.data()+m*K,K,R{});a[m*K+(L.in_group(i)?0:1)]=one();}
   else std::copy_n(u.data(),K,a.data()+m*K);
  };
  for(U d=0;d<x.docs;d++){
   L.check();U first=L.first(d),last=x.off[d+1],run=0;
   if(first==last){S.docs=addU(S.docs);continue;}
   L.weights(first,w.data());U forced=L.neutral(w.data(),u.data());(void)L.route(first);
   if(forced!=UINT64_MAX)S.forced_events=addU(S.forced_events);else{run=1;S.max_unforced=std::max(S.max_unforced,run);}
   for(U m=0;m<models;m++){reset_state(m,first);prod[m]=one();}
   if(slots)std::fill(A.begin(),A.end(),R{});S.events=addU(S.events);
   for(U i=first+1;i<last;i++){
    L.weights(i,w.data());forced=L.neutral(w.data(),u.data());U r=L.route(i);
    if(forced!=UINT64_MAX){S.forced_events=addU(S.forced_events);run=0;}else{run=addU(run);S.max_unforced=std::max(S.max_unforced,run);}
    for(U m=0;m<models;m++){
     L.check();U k=m*x.routes+r;R*p=a.data()+m*K,*next=b.data()+m*K;std::fill_n(next,K,R{});
     bool reward=slots&&m==count_lane;if(reward)std::fill(B.begin(),B.end(),R{});
     for(U e=off[k];e<off[k+1];e++){
      L.check();auto z=E[e];R c=kt(z.p,w[z.dst]),v=kt(p[z.src],c);
      next[z.dst]=kp(next[z.dst],v);S.matrix_edges=addU(S.matrix_edges);
      if(reward){
       for(U j=0;j<slots;j++){L.check();B[j*K+z.dst]=kp(B[j*K+z.dst],kt(A[j*K+z.src],c));S.reward_updates=addU(S.reward_updates);}
       if(z.slot!=UINT64_MAX)B[z.slot*K+z.dst]=kp(B[z.slot*K+z.dst],v);
      }
     }
     if(reward)A.swap(B);
     if(!modes[m]){
      if(!reward&&forced!=UINT64_MAX){
       // Every positive path now has the same actual latent state.
       // Factor out the exact segment likelihood, no division or
       // approximate posterior; counts lane keeps full reward mass.
       prod[m]=kt(prod[m],next[forced]);std::fill_n(p,K,R{});p[forced]=one();
      }else std::copy_n(next,K,p);
     }else{prod[m]=kt(prod[m],sum(next,K));reset_state(m,i);}
    }S.transitions=addU(S.transitions);S.events=addU(S.events);
   }
   if(last-first>1){
    for(U m=0;m<models;m++){
     R z=modes[m]?prod[m]:kt(prod[m],sum(a.data()+m*K,K));
     if(z.lo.m&&fl[m])addQI(lo[m],log.interval({z.lo,z.lo}).first);else fl[m]=0;
     if(z.hi.m&&fh[m])addQI(hi[m],log.interval({z.hi,z.hi}).second);else fh[m]=0;
     if(slots&&m==count_lane){
      if(!z.lo.m)S.count_complete=0;
      if(S.count_complete)for(U j=0;j<slots;j++){
       L.check();counts[j]=kp(counts[j],divR(sum(A.data()+j*K,K),z));S.count_updates=addU(S.count_updates);
      }
     }
    }
   }
   S.docs=addU(S.docs);
  }
  L.check();frozen_context::timecheck(t,sec);for(U m=0;m<models;m++)result[m]={tick(lo[m]),tick(hi[m]),fl[m],fh[m]};
  S.scan_seconds=elapsed(q);S.complete=1;
 }catch(const std::length_error&){S.reason=2;}catch(const std::bad_alloc&){S.reason=2;}catch(...){S.reason=1;}
 S.seconds=elapsed(t);*out=S;return 0;
}

