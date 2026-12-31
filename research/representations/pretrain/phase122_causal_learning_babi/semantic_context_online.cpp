// Portable KAT1 causal context-weighted donor observer. Reuses audited
// PPM admission and recent occurrence snapshot policy; no raw fixture.
#include "ppm_cic_occurrence.hpp"
struct KATParam{
 Param B;U depth,ticket;
 KATParam(Param b,U d,U u):B(std::move(b)),depth(d),ticket(u){if(!d||!u)throw std::invalid_argument("KAT1 positive fields");}
 static KATParam parse(const std::string&z){
  if(z.compare(0,4,"KAT1"))throw std::invalid_argument("KAT1");size_t p=4;
  U n=Param::var(z,p);if(n>z.size()-p)throw std::invalid_argument("KAT1 base frame");
  auto b=Param::parse(z.substr(p,size_t(n)));p+=n;U d=Param::var(z,p),u=Param::var(z,p);
  if(p!=z.size())throw std::invalid_argument("KAT1 trailing");return KATParam(std::move(b),d,u);
 }
};
struct KCCount{CF base{},match{};};
struct ContextShared:OccurrenceShared{
 U d,physical,tracked;bool contextual;
 U context_queries=0,context_scans=0,context_scan_upper=0,denom_time=UINT64_MAX,denom_value=0;
 static U length(const Param&B,U H,U d){return d<H?U(std::min<W>(H,W(B.K)+d)):std::min(H,B.K);}
 static U trackmax(const Param&B,U H,U d){
  U n=std::min(H,B.K);if(d>=H)return n;
  U b=U(std::min<W>(H,W(d)+B.K));
  return d<=n+1?std::max(n,b):n+b-d+1;
 }
 static W reserve(const Param&B,U H,U d){
  W E=W(std::min(H,B.K))*trackmax(B,H,d);
  return E*(2*sizeof(OccEvent)+2*sizeof(OccSlot)+6*sizeof(OccRec));
 }
 static U nodecap(const Param&B,U H,U d,U mem,int mode){
  if(mode<0||mode>2)throw std::invalid_argument("KAT source route");
  if(mode==1||!B.b)return 0;
  U q=std::min(H,B.K),L=length(B,H,d);W r=reserve(B,H,d)+2*W(H)+W(q+1)*2*sizeof(R)+2*W(L)*sizeof(UI)+sizeof(std::array<KCCount,256>)+2*sizeof(std::array<CF,256>)+sizeof(std::array<R,256>);
  if(std::min<U>(H,B.D+1)>L){
   W records=W(2)+W(H)*(3*W(std::min(B.D,H))+1);
   r+=std::min<W>(B.arena,W(2)*records*sizeof(PRec));
  }
  if(r>=mem)return 0;
  return std::min<U>(std::min<U>(UINT32_MAX,U((W(mem)-r)/sizeof(SharedNode))),checked(W(1)+intervals(H,L)));
 }
 ContextShared(const Param&B,U H,U depth,U mem,int mode):
 OccurrenceShared(B,H,nodecap(B,H,depth,mem,mode),true,0,H,mem,nodecap(B,H,depth,mem,mode)?2:1),
 d(depth),physical(length(B,H,depth)),tracked(trackmax(B,H,depth)),contextual(depth<H){
  if(mode==2&&B.b&&!indexed)throw std::length_error("KAT forced index cap");
  if(indexed){
   L=physical;share=std::min<U>(H,B.D+1)<=L;if(share)separate.reset();
   event_cap=checked(W(std::min(H,K))*tracked);entry_cap=std::min<U>(event_cap,UINT32_MAX-1);
   if(reserve(B,H,d)>mem)throw std::length_error("KAT occurrence reserve");
   peak_payload=peak_nodes=peak_recent=0;stat2();
  }
 }
 bool track(U l)const{return l<=K||(contextual&&(l==d||l>d&&l-d<=K));}
 void expire_context(U t0){
  // Denominator uses context occurrence end p<t and far cutoff t−K,
  // one earlier than extension snapshots: retain one more frame.
  U cut=t0>=K?t0-K:0;
  while(events&&fifo[first].end<=cut){auto e=fifo[first];first=(first+1)%fifo.size();events--;remove(e.node,e.end);}
  retired=cut;
 }
 void append(unsigned c){
  if(failed)throw std::runtime_error("failed KAT source");
  try{
   prepare();if(!indexed){OccurrenceShared::append(c);return;}
   U n=std::min(L,t+1),nt=t+1;
   size_t need=N.size()+n;if(N.capacity()<need){
    peak_scratch=std::max(peak_scratch,checked(W(N.capacity())*sizeof(SharedNode)));
    N.reserve(std::min<U>(max_nodes,std::max<U>(need,2*U(N.capacity()))));
   }
   std::vector<UI>S;S.reserve(n);S.push_back(child(0,c));for(U j=1;j<n;j++)S.push_back(child(suffix[j-1],c));
   if(share){
    mark_out(S[0]);for(U j=1;j<=B.D&&j<=t;j++){
     UI u=suffix[j-1];if(!(N[u].flags&CTX)){
      if(logical_used+2>B.arena/sizeof(PRec)){logical_drop++;break;}
      N[u].flags|=CTX;logical_used+=2;
     }mark_out(S[j]);
    }
   }
   expire_context(nt);
   for(U j=0;j<n;j++){
    UI v=S[j];if(N[v].count==UINT32_MAX)throw std::overflow_error("KAT true occurrence");N[v].count++;
    if(track(j+1)&&nt>retired)insert(v,UI(nt));
   }
   suffix.swap(S);updates=checked(W(updates)+n);recent_records=events;N[0].total=intervals(nt,K);
   if(!share){size_t p=hist.size();hist.push_back(char(c));separate->observe(hist,p);if(hist.size()>B.D)hist.erase(0,hist.size()-B.D);}
   raw.push_back(char(c));t++;stat2();
  }catch(...){failed=true;os.failed=1;throw;}
 }
 U denom(){
  if(!contextual||t<d||!t)return 0;
  if(denom_time==t)return denom_value;
  context_queries=checked(W(context_queries)+1);
  if(indexed){
   // A context word occurrence's exclusive END p is the donor START.
   // virtual depth1 at m=t−1 yields min(K,t−p), excludes current p=t.
   U z=snapshot(suffix[d-1],t-1,1).total;
   if(z>intervals(t,K))throw std::runtime_error("context denominator");denom_time=t;denom_value=z;return z;
  }
  context_scans++;context_scan_upper=checked(W(context_scan_upper)+W(t-d)*d);W z=0;
  for(U p=d;p<t;p++)if(!std::memcmp(raw.data()+p-d,raw.data()+t-d,size_t(d)))z+=std::min(K,t-p);
  denom_time=t;denom_value=checked(z);return denom_value;
 }
 std::array<CF,256> match_all(U age){
  std::array<CF,256>Z{};if(age>=K||age>t||!contextual)return Z;U i=t-age,r=age+1;
  if(i<d)return Z;context_queries=checked(W(context_queries)+1);
  if(indexed){
   UI v=suffix[d+age-1];
   for(UI c=N[v].first;c;c=N[c].next)Z[N[c].byte]=snapshot(c,i,r);
  }else{
   context_scans++;U n=i>=d+r?i-d-r+1:0;
   context_scan_upper=checked(W(context_scan_upper)+W(n)*(d+age));
   for(U p=d;p+r<=i;p++){
    if(std::memcmp(raw.data()+p-d,raw.data()+i-d,size_t(d))||age&&std::memcmp(raw.data()+p,raw.data()+i,size_t(age)))continue;
    auto&x=Z[uint8_t(raw[p+age])];x.count++;x.total=checked(W(x.total)+std::min(K,i-p)-age);
   }
  }return Z;
 }
 CF match_one(U age,unsigned c){
  if(age>=K||age>t||!contextual)return {};U i=t-age,r=age+1;if(i<d)return {};
  if(!indexed)return match_all(age)[c];
  context_queries=checked(W(context_queries)+1);UI v=find(suffix[d+age-1],c);
  return v?snapshot(v,i,r):CF{};
 }
 KCCount weighted(U age,unsigned c){
  CF x=OccurrenceShared::extension(age,c),y=match_one(age,c);
  if(y.count>x.count||y.total>x.total)throw std::runtime_error("context subset");return {x,y};
 }
 std::array<KCCount,256> weighted_all(U age){
  auto a=OccurrenceShared::all(age),b=match_all(age);std::array<KCCount,256>Z{};
  for(unsigned c=0;c<256;c++){
   if(b[c].count>a[c].count||b[c].total>a[c].total)throw std::runtime_error("context subset vector");Z[c]={a[c],b[c]};
  }return Z;
 }
};
static W kw(U a,U b,U u){W q=W(b)*u;if(q>~W(0)-a)throw std::overflow_error("KAT integer width");return q+a;}
static constexpr I KAT_EXP=std::numeric_limits<I>::max()/4-256;
static S ks(S a){if((!a.m&&a.e)||(a.m&&a.m<(U(1)<<63))||a.e<-KAT_EXP||a.e>KAT_EXP)throw std::length_error("KAT exponent");return a;}
static R kr(R a){ks(a.lo);ks(a.hi);if(cmpS(a.lo,a.hi)>0)throw std::runtime_error("KAT interval");return a;}
static R kp(R a,R b){kr(a);kr(b);return kr(plus(a,b));}
static R kt(R a,R b){kr(a);kr(b);return kr(times(a,b));}
static R ki(W n){return kr({norm(n,0,false),norm(n,0,true)});}
static R kd(R a,W d){
 if(!d)throw std::runtime_error("KAT denominator");R b=ki(d);kr(a);
 return kr({divideS(a.lo,b.hi,false),divideS(a.hi,b.lo,true)});
}
static R kg(R a,U n,U d){kr(a);return kr(rat(a,n,d));}
static R km(R a,W n){return kt(a,ki(n));}
struct KATStats{
 U bytes,queries,ambiguous,peak_copy,S_payload,S_nodes,S_ring,S_index_queries,S_scan_queries,S_scan_bytes,S_updates,S_drops,
   ppm_used,ppm_dropped,context_queries,context_scans,context_scan_upper,occ_named,occ_peak,failed;
};
struct KATObserver{
 KATParam M;ContextShared S0;U H,L,mem;R A=one(),T=one();std::vector<R>P,Qp;
 U calls=0,ambiguous=0,peak_copy=0;bool failed=false;
 KATObserver(std::string z,U h,U memory,int mode):
  M(KATParam::parse(z)),S0(M.B,h,M.depth,memory,mode),H(h),L(ppm_l(M.B,h,memory)),mem(memory),P(L+1),Qp(L+1){cap();}
 void cap(){
  W bytes=W(S0.payload())+W(P.capacity()+Qp.capacity())*sizeof(R)
    +sizeof(std::array<KCCount,256>)+2*sizeof(std::array<CF,256>)+sizeof(std::array<R,256>);
  if(bytes>mem)throw std::length_error("KAT online named payload");
 }
 void ready(){if(failed||S0.failed)throw std::runtime_error("failed KAT session");S0.prepare();}
 R literal(){return S0.t&&M.B.b?kg(A,M.B.a,M.B.T):A;}
 R copy(){
  if(!S0.t||!M.B.b)return {};
  U d0=intervals(S0.t,M.B.K),dd=S0.denom();if(dd>d0)throw std::runtime_error("KAT normalization");
  return kd(kg(A,M.B.b,M.B.T),kw(d0,dd,M.ticket));
 }
 template<class Fn>void each(Fn f){
  R v=copy();if(v.hi.m)f(U(0),v);
  for(U l=1;l<L&&l<=S0.t;l++)if(P[l].hi.m)f(l,P[l]);
 }
 std::array<R,256> weights(){
  ready();auto z=S0.base_vec();R a=literal();for(auto&x:z)x=kt(x,a);
  each([&](U l,R v){auto Q=S0.weighted_all(l);for(unsigned c=0;c<256;c++){
   W n=kw(Q[c].base.total,Q[c].match.total,M.ticket);if(n)z[c]=kp(z[c],km(v,n));
  }});calls++;cap();return z;
 }
 int greedy(){
  auto z=weights();unsigned best=0;for(unsigned c=1;c<256;c++)if(cmpS(z[c].lo,z[best].lo)>0)best=c;
  for(unsigned c=0;c<256;c++)if(c!=best&&cmpS(z[best].lo,z[c].hi)<=0){ambiguous++;return -1;}return int(best);
 }
 R observe(unsigned c){
  if(c>=256)throw std::invalid_argument("KAT byte");ready();
  R a=kt(literal(),S0.base_prob(c)),t=a;std::fill(Qp.begin(),Qp.end(),R{});U active=0;
  each([&](U l,R v){
   auto q=S0.weighted(l,c);W n=kw(q.base.count,q.match.count,M.ticket),z=kw(q.base.total,q.match.total,M.ticket);
   if(n>z)throw std::runtime_error("KAT strict count");
   if(n)a=kp(a,km(v,n));if(z)t=kp(t,km(v,z));
   if(z>n){if(l+1>=L)throw std::runtime_error("KAT pending extent");Qp[l+1]=v;active++;}
  });
  R p=kr(probRatio(kr(t),kr(T)));A=a;T=t;P.swap(Qp);S0.append(c);peak_copy=std::max(peak_copy,active);cap();return p;
 }
};
extern "C" void* kat_new(const void*z,U n,U H,U memory,int mode,int*rc)noexcept{
 try{if(!z||!rc||n>SIZE_MAX)return nullptr;*rc=2;auto p=std::make_unique<KATObserver>(std::string((const char*)z,size_t(n)),H,memory,mode);*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void kat_free(void*p)noexcept{delete static_cast<KATObserver*>(p);}
extern "C" int kat_weights(void*p,R*out)noexcept{
 try{auto&x=*static_cast<KATObserver*>(p);auto z=x.weights();std::copy(z.begin(),z.end(),out);return 0;}
 catch(...){if(p)static_cast<KATObserver*>(p)->failed=true;return 2;}
}
extern "C" int kat_greedy(void*p,int*out)noexcept{
 try{*out=static_cast<KATObserver*>(p)->greedy();return 0;}catch(...){if(p)static_cast<KATObserver*>(p)->failed=true;return 2;}
}
extern "C" int kat_observe(void*p,unsigned c,R*out)noexcept{
 try{*out=static_cast<KATObserver*>(p)->observe(c);return 0;}catch(...){if(p)static_cast<KATObserver*>(p)->failed=true;return 2;}
}
extern "C" int kat_mass(void*p,R*out)noexcept{
 try{auto&x=*static_cast<KATObserver*>(p);if(x.failed||x.S0.failed)return 2;out[0]=x.A;out[1]=x.T;return 0;}catch(...){return 2;}
}
extern "C" int kat_counts(void*p,U age,unsigned c,U*out)noexcept{
 try{auto&x=*static_cast<KATObserver*>(p);if(x.failed||x.S0.failed||!out||c>=256)return 2;
  auto q=x.S0.weighted(age,c);out[0]=q.base.count;out[1]=q.base.total;out[2]=q.match.count;out[3]=q.match.total;out[4]=x.S0.denom();return 0;
 }catch(...){return 2;}
}
extern "C" int kat_stats(void*p,KATStats*out)noexcept{
 try{auto&x=*static_cast<KATObserver*>(p);auto&s=x.S0;*out={s.t,x.calls,x.ambiguous,x.peak_copy,s.peak_payload,s.peak_nodes,s.peak_recent,
  s.index_queries,s.scan_queries,s.scan_bytes,s.updates,s.drops,s.used(),s.dropped(),s.context_queries,s.context_scans,s.context_scan_upper,
  s.os.occ_named,s.os.peak_occ_named,U(x.failed||s.failed)};return 0;}catch(...){return 2;}
}
