// Selected pre-byte DGR target + set probability + cross-moment stream.
// Uses the same actual observer and never changes its law or update.
#include "dgr_target_ledger.cpp"
namespace dgr_selected {
using namespace dgr_targets;
using frozen_context::Word;
struct Mask{U a[4];};
struct Plan{U first,n,mfirst,mn,emit;};
struct Moment{U a,b,joint,slot,weight;}; // local distinct feature indices
struct Range{U begin,end,plan;};
struct Acc{
 R pA{},pB{},pAB{},pApB{},oApB{},oBpA{};
 Word mass{},oA{},oB{},oAB{};U updates=0;
};
struct Stats{
 LedgerStats old{};
 U ranges=0,plans=0,features=0,moments=0,slots=0,
 requested_events=0,requested_queries=0,events_done=0,queries_done=0,
 moment_updates=0,selected_target_rows=0,
 direct_events=0,shared_events=0,route_probes=0,base_set_evals=0,byte_queries=0,
 local_weight_scans=0,local_weight_searches=0,shared_sums=0,
 route_direct_units=0,route_shared_units=0,scratch_bytes=0,
 full_targets=0,selected_targets=0,queries_delivered=0,selected_delivered=0,events_delivered=0,chunks=0,streamed=0;
 double prepare_seconds=0,query_seconds=0,moment_seconds=0,observe_seconds=0;
};
static_assert(sizeof(Mask)==32&&sizeof(Plan)==40&&sizeof(Moment)==40&&sizeof(Range)==24&&sizeof(Acc)==264&&sizeof(Stats)==440);
static bool has(const Mask&m,unsigned c){return (m.a[c>>6]>>(c&63))&1;}
static unsigned pop(const Mask&m){unsigned n=0;for(U z:m.a)n+=__builtin_popcountll(z);return n;}
template<class F>static void members(const Mask&m,F&&f){
 for(unsigned j=0;j<4;j++)for(U z=m.a[j];z;z&=z-1)f(j*64+__builtin_ctzll(z));
}
static Mask outside(Mask m){for(auto&z:m.a)z=~z;return m;}
static bool intersection(const Mask&a,const Mask&b,const Mask&c){for(unsigned i=0;i<4;i++)if((a.a[i]&b.a[i])!=c.a[i])return false;return true;}
static W wd(Word z){return W(z.hi)<<64|z.lo;}
static Word addw(Word a,U b){return frozen_context::word(frozen_context::add(wd(a),b));}
static void count(U&v,U n=1){v=checked(W(v)+n);}
static void proper_set(R p,unsigned k){
 kr(p);if((k&&!p.lo.m)||cmpS(p.hi,one().hi)>0)throw std::domain_error("DGR selected proper set");
}
static U local_cost(const frozen_context::Row&r,unsigned k){
 // Named upper on actual row-record inspections, not measured cycles.
 // Compute exact positive local ticket total via its smaller side.
 unsigned q=std::min(k,256-k);U scan=r.n,search=U(q)*frozen_context::wb(W(r.n)+1);
 return std::min(scan,search);
}
static W local_sum(Model&m,UI row,const Mask&mask,unsigned k,Stats&s){
 const auto&r=m.F[row];unsigned q=std::min(k,256-k);W z=0;
 if(!q)return k?r.den-r.lambda:0;
 if(r.n<=U(q)*frozen_context::wb(W(r.n)+1)){
  for(U j=0;j<r.n;j++){const auto&a=m.A[r.off+j];if(has(mask,a.byte))z+=a.ticket;}
  count(s.local_weight_scans,r.n);
 }else{
  Mask small=k<=128?mask:outside(mask);
  members(small,[&](unsigned c){z+=m.weight(row,c);});count(s.local_weight_searches,q);
  if(k>128)z=r.den-r.lambda-z; // exact INTEGER local complement
 }
 if(z>r.den-r.lambda)throw std::logic_error("DGR local set ticket mass");
 return z;
}
static R base_set(GInterval&x,const Mask&mask,unsigned k,Stats&s){
 // Immutable FNG law grouped BEFORE any interval summation. This is
 // exactly E_B[1_mask], including complement, never subtraction of
 // nearly equal floating or interval probabilities.
 auto&m=x.m;UI leaf=m.N[x.state].emit;m.path(leaf);count(s.base_set_evals);
 if(m.F[leaf].D){
  W n=k;
  for(auto i=m.chain.rbegin();i!=m.chain.rend();i++){
   const auto&r=m.F[*i];W a=local_sum(m,*i,mask,k,s);
   n=frozen_context::add(frozen_context::mul(r.lambda,n),frozen_context::mul(a,m.F[r.parent].D));
   if(n>r.D)throw std::logic_error("DGR exact set numerator");
  }return frozen_context::proper(kd(ki(n),m.F[leaf].D));
 }
 R p=kd(ki(k),256);
 for(auto i=m.chain.rbegin();i!=m.chain.rend();i++){
  const auto&r=m.F[*i];p=frozen_context::proper(kd(kp(km(p,r.lambda),ki(local_sum(m,*i,mask,k,s))),r.den));
 }return p;
}
static R set_probability(GInterval&x,const Mask&mask,unsigned k,Stats&s){
 if(!k)return {};if(k==256)return one();
 if(k==1){unsigned c=0;members(mask,[&](unsigned y){c=y;});count(s.byte_queries);return x.probability(c);}
 R p=base_set(x,mask,k,s);if(x.neutral())return p;
 R corr{};members(mask,[&](unsigned c){if(x.used[c])corr=kp(corr,x.corr[c]);});
 return frozen_context::proper(divR(kp(kt(p,x.common),corr),x.total));
}
struct PStat{Mask all{};U union_n=0,memberships=0,groups=0,nontrivial=0;UI last_leaf=NIL;bool shared=false;};
static_assert(sizeof(PStat)==72);
static std::pair<W,W> work(GInterval&x,Plan p,const U*refs,const Mask*F,const PStat&ps){
 // Explicit logical arithmetic+record-visit proxy. Neither an actual
 // wall bound nor claim of optimality. All costs to inspect plan/leaf
 // charged by actual call telemetry; no learned/invented timing ratio.
 auto&m=x.m;UI leaf=m.N[x.state].emit;W d=0,h=0;U depth=0;
 for(UI row=leaf;row;row=m.F[row].parent){
  ++depth;const auto&r=m.F[row];W lookup=frozen_context::wb(W(r.n)+1);
  h+=W(ps.union_n)*(lookup+3);
  for(U j=0;j<p.n;j++){unsigned k=pop(F[refs[p.first+j]]);if(k&&k<256)d+=(k==1?lookup:local_cost(r,k))+3;}
 }
 // Normalization, correction, summation. For group direct, actual
 // membership iteration; for shared, cached singleton transfer and
 // positive set addition. Empty/full groups are O(1) on both routes.
 d+=W(ps.nontrivial)*5+ps.memberships;
 h+=W(ps.union_n)*5+ps.memberships+ps.nontrivial;
 return {d,h};
}
static void accumulate(Acc&a,const Moment&m,const Plan&p,const U*refs,const Mask*F,const R*Q,unsigned y){
 const R A=Q[m.a],B=Q[m.b],J=Q[m.joint];
 bool oa=has(F[refs[p.first+m.a]],y),ob=has(F[refs[p.first+m.b]],y);U w=m.weight;
 a.mass=addw(a.mass,w);if(oa)a.oA=addw(a.oA,w);if(ob)a.oB=addw(a.oB,w);if(oa&&ob)a.oAB=addw(a.oAB,w);
 a.pA=kp(a.pA,km(A,w));a.pB=kp(a.pB,km(B,w));a.pAB=kp(a.pAB,km(J,w));
 a.pApB=kp(a.pApB,km(kt(A,B),w));if(oa)a.oApB=kp(a.oApB,km(B,w));if(ob)a.oBpA=kp(a.oBpA,km(A,w));count(a.updates);
}
using Sink=int(*)(void*,U,U,U,U,const R*,U,const R*);
extern "C" int dgr_selected_ledger(void*ptr,const void*raw,U n,const U*off,U nd,
 const Mask*F,U nf,const U*refs,U nr,const Plan*P,U np,const Moment*M,U nm,const Range*G,U ng,
 R*query,U nq,R*selected,U ns,R*targets,U nt,U*prefix,U npre,unsigned bits,Acc*acc,U na,
 Sink sink,void*context,U total_cap,double seconds,unsigned route,Stats*out)noexcept{
 if(!out)return 2;auto t=Clock::now();Stats s;s.ranges=ng;s.plans=np;s.features=nf;s.moments=nm;s.slots=na;
 auto&old=s.old;old.requested=n;old.capacity=nt;old.docs_requested=nd;old.prefix_bits=bits;
 s.full_targets=nt!=0;s.selected_targets=ns!=0;s.streamed=bool(sink);
 GInterval*x=nullptr;bool begun=false;
 try{
  if(!ptr||!std::isfinite(seconds)||seconds<=0||!total_cap||nd==UINT64_MAX||!nd&&n||route>2||
    nt&&nt!=n||bits>55||bits&&npre!=W(n)+1||!bits&&(prefix||npre))throw std::invalid_argument("DGR selected ledger topology");
  std::array<Address,12>A={region(raw,n),region(off,W(nd+1)*sizeof(U),alignof(U)),
   region(F,W(nf)*sizeof(Mask),alignof(Mask)),region(refs,W(nr)*sizeof(U),alignof(U)),
   region(P,W(np)*sizeof(Plan),alignof(Plan)),region(M,W(nm)*sizeof(Moment),alignof(Moment)),
   region(G,W(ng)*sizeof(Range),alignof(Range)),region(query,W(nq)*sizeof(R),alignof(R)),
   region(selected,W(ns)*sizeof(R),alignof(R)),region(targets,W(nt)*sizeof(R),alignof(R)),
   region(prefix,W(npre)*sizeof(U),alignof(U)),region(acc,W(na)*sizeof(Acc),alignof(Acc))};
  Address O=region(out,sizeof(Stats),alignof(Stats));for(unsigned i=0;i<A.size();i++){
   if(overlaps(A[i],O))return 2;for(unsigned j=0;j<i;j++)if(overlaps(A[i],A[j]))return 2;
  }
  if(off[0]||off[nd]!=n)throw std::invalid_argument("DGR selected doc framing");
  for(U d=0;d<nd;d++){timecheck(t,seconds);if(off[d]>off[d+1])throw std::invalid_argument("DGR selected offsets");}
  W ext=W(n)+W(nd+1)*sizeof(U)+W(nf)*sizeof(Mask)+W(nr)*sizeof(U)+W(np)*sizeof(Plan)+W(nm)*sizeof(Moment)+W(ng)*sizeof(Range)
   +W(nq+W(ns)+nt)*sizeof(R)+W(npre)*sizeof(U)+W(na)*sizeof(Acc)+sizeof(Stats);
  old.external_bytes=checked(ext);old.named_limit=total_cap;if(ext>=total_cap)throw std::length_error("DGR selected external packet cap");
  x=dynamic_cast<GInterval*>(static_cast<ncl_online::Base*>(ptr));if(!x)throw std::invalid_argument("DGR selected actual interval observer");
  // Validate complete immutable plan/range support, actual output
  // extents, distinct per-event destination slots for transaction.
  U rf=0,mf=0,maxq=0,maxm=0,maxemit=0;W ne=0,no=0;U last=0;
  for(U j=0;j<np;j++){
   timecheck(t,seconds);auto p=P[j];
   if(p.first!=rf||p.mfirst!=mf||p.n>nr-rf||p.mn>nm-mf||p.emit>1||!p.n||(!p.emit&&!p.mn))throw std::invalid_argument("DGR query plan");
   U prev=UINT64_MAX;for(U k=0;k<p.n;k++){
    U z=refs[rf+k];if(z>=nf||k&&z<=prev)throw std::invalid_argument("DGR sorted distinct feature refs");prev=z;
   }
   prev=UINT64_MAX;for(U k=0;k<p.mn;k++){
    const auto&m=M[mf+k];if(m.a>=p.n||m.b>=p.n||m.joint>=p.n||m.slot>=na||!m.weight||k&&m.slot<=prev||
     !intersection(F[refs[rf+m.a]],F[refs[rf+m.b]],F[refs[rf+m.joint]]))throw std::invalid_argument("DGR moment recipe");
    prev=m.slot;
   }
   rf+=p.n;mf+=p.mn;maxq=std::max(maxq,p.n);maxm=std::max(maxm,p.mn);
  }
  if(rf!=nr||mf!=nm)throw std::invalid_argument("DGR plan trailing records");
  for(U j=0;j<ng;j++){
   timecheck(t,seconds);auto g=G[j];if(g.begin<last||g.end<=g.begin||g.end>n||g.plan>=np)throw std::invalid_argument("DGR causal support range");
   U len=g.end-g.begin,e=P[g.plan].n*P[g.plan].emit;ne+=len;no+=W(len)*e;maxemit=std::max(maxemit,e);last=g.end;
   if(no>UINT64_MAX)throw std::length_error("DGR selected query extent");
  }
  if(ne>UINT64_MAX||(!sink&&(no!=nq||ns&&ns!=ne))||(sink&&(nq<maxemit||nq>no||ns>ne||!nq&&!ns)))throw std::invalid_argument("DGR selected output capacity");
  s.requested_events=U(ne);s.requested_queries=U(no);
  W scratch=W(np)*sizeof(PStat)+W(maxq)*sizeof(R)+W(maxm)*sizeof(Acc)+sizeof(std::array<R,256>);
  U old_cache=checked(x->cache.named());U cap=std::min<U>(x->memory,U(W(total_cap)-ext));
  if(scratch>=cap||scratch>SIZE_MAX)throw std::length_error("DGR selected query scratch");
  // Reserve exact array payload before allocating; no optional cache
  // may consume the already admitted scratch simultaneously.
  s.scratch_bytes=checked(scratch);ncl_online::Restore restore(*x,cap-s.scratch_bytes);x->room();
  std::unique_ptr<PStat[]>PS(new PStat[np]{});std::unique_ptr<R[]>Q(new R[maxq]{});
  std::unique_ptr<Acc[]>T(new Acc[maxm]{});std::array<R,256>bytes{};
  old.cache_evicted=old_cache-std::min<U>(old_cache,checked(x->cache.named()));
  old.resident_start=checked(x->named());old.base_named_start=x->m.named();
  for(U j=0;j<np;j++){
   auto p=P[j];auto&z=PS[j];for(U k=0;k<p.n;k++){
    auto f=F[refs[p.first+k]];unsigned len=pop(f);if(!len||len==256)continue;
    count(z.nontrivial);count(z.memberships,len);z.groups+=len>1;for(unsigned r=0;r<4;r++)z.all.a[r]|=f.a[r];
   }z.union_n=pop(z.all);timecheck(t,seconds);
  }
  for(U j=0;j<na;j++)acc[j]={};
  x->begin(seconds-elapsed(t));begun=true;s.prepare_seconds=elapsed(t);
  auto*r=static_cast<const uint8_t*>(raw);std::vector<frozen_context::LogSlot>none;
  frozen_context::Score tele;frozen_context::Log L(bits?bits:1,none,tele);U sum=0;if(bits)prefix[0]=0;
  U rg=0,cq=0,cs=0,ce=0;
  auto flush=[&](){
   if(!sink||!ce)return;
   x->check();
   if(sink(context,s.events_delivered,ce,s.queries_delivered,cq,query,cs,selected))throw std::length_error("DGR selected sink refused");
   // The sink returned success on exactly this borrowed chunk.
   s.events_delivered+=ce;s.queries_delivered+=cq;s.selected_delivered+=cs;++s.chunks;
   ce=cq=cs=0;x->check();
  };
  try{
   for(U d=0;d<nd;d++){
    x->check();x->reset();
    for(U i=off[d];i<off[d+1];i++){
     x->check();while(rg<ng&&G[rg].end<=i)++rg;
     bool use=rg<ng&&G[rg].begin<=i;Plan p{};unsigned y=r[i];
     if(use){
      p=P[G[rg].plan];
      if(sink&&ce&&(p.emit&&p.n>nq-cq||ns&&cs==ns))flush();
      auto h=Clock::now();auto&ps=PS[G[rg].plan];x->queryG();
      bool shared=route==2;
      if(!route&&ps.groups&&ps.nontrivial>1){
       // One group by itself always favors grouped recurrence in
       // this proxy. Reuse last same-plan/leaf decision otherwise.
       UI leaf=x->m.N[x->state].emit;
       if(ps.last_leaf!=leaf){
        ++s.route_probes;auto a=work(*x,p,refs,F,ps);
        count(s.route_direct_units,checked(a.first));count(s.route_shared_units,checked(a.second));
        ps.shared=a.second<a.first;ps.last_leaf=leaf;
       }shared=ps.shared;
      }
      if(shared){
       ++s.shared_events;members(ps.all,[&](unsigned c){bytes[c]=x->probability(c);count(s.byte_queries);});
       for(U k=0;k<p.n;k++){
        auto f=F[refs[p.first+k]];unsigned len=pop(f);R z{};
        if(len==256)z=one();else members(f,[&](unsigned c){z=kp(z,bytes[c]);count(s.shared_sums);});
        Q[k]=frozen_context::proper(z);proper_set(Q[k],len);x->check();
       }
      }else{
       ++s.direct_events;for(U k=0;k<p.n;k++){auto f=F[refs[p.first+k]];unsigned len=pop(f);Q[k]=set_probability(*x,f,len,s);proper_set(Q[k],len);x->check();}
      }
      s.query_seconds+=elapsed(h);h=Clock::now();
      for(U k=0;k<p.mn;k++){const auto&m=M[p.mfirst+k];T[k]=acc[m.slot];accumulate(T[k],m,p,refs,F,Q.get(),y);x->check();}
      // Admission of cumulative telemetry before actual observation.
      if(p.mn>UINT64_MAX-s.moment_updates)throw std::overflow_error("DGR moment update extent");
      s.moment_seconds+=elapsed(h);
     }
     auto h=Clock::now();R target=x->observe(y);double obs=elapsed(h);old.observe_seconds+=obs;s.observe_seconds+=obs;++old.committed;
     h=Clock::now();try{validate(target);}catch(...){old.reason=3;throw;}old.validation_seconds+=elapsed(h);
     // Atomic publish after successful actual byte commit and target
     // validation; every following operation here is allocation-free.
     if(nt)targets[old.targets_written]=target;++old.targets_written;
     if(use){
      if(ns){selected[sink?cs:s.selected_target_rows]=target;++s.selected_target_rows;if(sink)++cs;}
      if(p.emit){std::copy_n(Q.get(),p.n,query+(sink?cq:s.queries_done));s.queries_done+=p.n;if(sink)cq+=p.n;}
      for(U k=0;k<p.mn;k++)acc[M[p.mfirst+k].slot]=T[k];
      s.moment_updates+=p.mn;++s.events_done;
      if(sink)++ce;else {s.events_delivered=s.events_done;s.queries_delivered=s.queries_done;s.selected_delivered=s.selected_target_rows;}
     }
     if(bits&&!old.prefix_reason){h=Clock::now();++old.log_evals;
      try{sum=nll_upper(target,bits,L,sum);prefix[++old.prefix_rows]=sum;}
      catch(const std::overflow_error&){old.prefix_reason=1;}catch(...){old.prefix_reason=2;}
      old.log_seconds+=elapsed(h);
     }
     x->check();
    }++old.docs_done;
   }flush();x->check();
  }catch(...){if(!old.reason)old.reason=2;}
  old.resident_end=checked(x->named());old.base_named_end=x->m.named();
  if(!old.reason&&(old.targets_written!=n||old.committed!=n||old.docs_done!=nd||s.events_done!=ne||s.queries_done!=no||s.selected_target_rows!=(ns?ne:0)||s.events_delivered!=ne||s.queries_delivered!=no||s.selected_delivered!=(ns?ne:0)))old.reason=2;
  try{timecheck(t,seconds);}catch(...){if(!old.reason)old.reason=2;}
 }catch(...){if(!old.reason)old.reason=begun?2:1;}
 if(bits&&!old.prefix_reason&&old.prefix_rows!=n)old.prefix_reason=3;
 old.seconds=elapsed(t);*out=s;return 0;
}
} // namespace dgr_selected
