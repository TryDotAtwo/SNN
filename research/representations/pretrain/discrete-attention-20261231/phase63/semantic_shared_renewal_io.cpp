// Reusable immutable PPM/COPY preparation and sparse semantic
// forward/backward posterior-consumer ABI. No corpus.
#define main semantic_shared_cli_main
#include "semantic_shared_renewal.cpp"
#undef main
#include <memory>
struct SIOPlan{
 R baseline{},base_inverse{};U raw_bytes=0,ppm_records=0,ppm_dropped=0,ppm_capacity=0,copy_events=0,copy_named_peak=0;
 double ppm_seconds=0,copy_seconds=0,baseline_seconds=0,total_seconds=0;
};
struct SIOScore{
 R raw{},relative_paid{},complete{},censor{};int32_t sign=2;uint32_t pad=0;
 U terms=0,ring_bytes=0;double seconds=0;
};
struct SIOPosterior{
 R backward{},forward{};U active=0,terms=0,named_scratch=0;double backward_seconds=0,forward_seconds=0,total_seconds=0;
};
struct SIOOracle{S relative_paid_upper{};int32_t excluded=0;uint32_t pad=0;double seconds=0;};
struct SIHandle{
 std::string raw;std::vector<R>inv;std::unique_ptr<CopyIndex>C;Head empty;U a,b;Run baseline;SIOPlan plan;
 SIHandle(const void*data,U n,U depth,U arena,U K,U ca,U cb,U memory,double seconds):a(ca),b(cb){
  auto start=Clock::now();if(n&&!data||n>=UINT32_MAX||depth>UINT32_MAX)throw Halt("raw ABI");
  if(n)raw.assign(static_cast<const char*>(data),size_t(n));inv.resize(n);R z=one();
  {LazyPPM P(arena,UI(depth));
   for(U i=0;i<n;i++){checktime(start,seconds);inv[i]=rr(P.inverse(P.path(raw,i,false),uint8_t(raw[i])));z=mp(z,inv[i]);P.observe(raw,i);}
   plan.ppm_records=P.used;plan.ppm_dropped=P.dropped;plan.ppm_capacity=P.r.capacity()*sizeof(PRec);
  }
  plan.ppm_seconds=elapsed(start);plan.raw_bytes=n;plan.base_inverse=z;
  C=std::make_unique<CopyIndex>(raw,K,memory,start,seconds);plan.copy_events=C->nz;plan.copy_named_peak=C->named_peak;plan.copy_seconds=C->seconds;
  Combined X(raw,inv,*C,empty,a,b);baseline=X.score(1,0,start,seconds);plan.baseline=baseline.raw;plan.baseline_seconds=baseline.sec;plan.total_seconds=elapsed(start);
 }
 Head head(const void*p,U n)const{if(n&&!p)throw Halt("NSL ABI");return Head(std::string(static_cast<const char*>(p),size_t(n)),raw.size());}
};
static SIOPosterior post(const Combined&V,U ga,U gb,R*out_old,U oldn,R*out_sem,U termn,double sec,U memory){
 auto start=Clock::now();if(!ga&&!gb||W(ga)+gb>UINT64_MAX)throw Halt("semantic gate");
 U G=ga+gb,N=V.N,P=V.P;const Head&H=V.H;const CopyIndex&C=V.C;
 if(oldn!=H.A.size()||termn!=H.terms||oldn&&!out_old||termn&&!out_sem)throw Halt("posterior output ABI");
 W named=W(P+oldn+termn)*sizeof(R)+W(oldn+1)*sizeof(U);
 if(named>memory)throw Halt("posterior named scratch");
 // No N-length beta vector. Cache only active old-branch suffix
 // and individual native event continuation masses.
 std::vector<R>F(P),old(oldn),sem(termn);std::vector<U>ptr(oldn+1);
 for(U j=0;j<oldn;j++)ptr[j+1]=ptr[j]+H.A[j].T.size();if(ptr.back()!=termn)throw Halt("term prefix");
 F[N%P]=one();U j=H.A.size();
 for(U i=N;i>0;){
  --i;checktime(start,sec);const Launch*S0=nullptr;U id=0;
  if(j&&H.A[j-1].pos==i){id=--j;S0=&H.A[id];}
  R ov=i?rt(F[(i+1)%P],V.a,V.T):F[(i+1)%P],sv{},v=one();
  U len=V.b?C.row(i):0,rem=N-i,mx=len;if(V.b&&C.censor[i])mx=std::max(mx,rem);
  if(S0&&!S0->T.empty())mx=std::max<U>(mx,S0->T.back().l);
  U d0=i?intervals(i,C.K):0,h=0;
  for(U l=1;l<=mx;l++){
   v=mp(v,V.inv[i+l-1]);
   if(l<=len)ov=ap(ov,rt(rt(mp(v,F[(i+l)%P]),C.get(i,l),d0),V.b,V.T));
   if(V.b&&l==rem&&C.censor[i])ov=ap(ov,rt(rt(v,C.censor[i],d0),V.b,V.T));
   if(S0)while(h<S0->T.size()&&S0->T[h].l==l){
    auto&e=S0->T[h];R q=mp(mp(v,e.p),e.censor?one():F[(i+l)%P]);sem[ptr[id]+h]=q;sv=ap(sv,q);++h;
   }
  }
  if(S0){old[id]=ov;F[i%P]=ap(rt(ov,ga,G),rt(sv,gb,G));}
  else F[i%P]=ov;
 }
 R Z=F[0];if(!Z.lo.m)throw Halt("positive posterior evidence");double back=elapsed(start);
 std::fill(F.begin(),F.end(),R{});F[0]=one();R tail{};j=0;auto t=Clock::now();
 for(U i=0;i<N;i++){
  checktime(start,sec);R z=F[i%P];F[i%P]={};const Launch*S0=nullptr;U id=0;
  if(j<H.A.size()&&H.A[j].pos==i){id=j;S0=&H.A[j++];}
  R ov=S0?rt(z,ga,G):z,sv=S0?rt(z,gb,G):R{};
  if(S0){
   out_old[id]=pm(divideR(mp(ov,old[id]),Z));
   for(U h=ptr[id];h<ptr[id+1];h++)out_sem[h]=pm(divideR(mp(sv,sem[h]),Z));
  }
  F[(i+1)%P]=ap(F[(i+1)%P],i?rt(ov,V.a,V.T):ov);
  U len=V.b?C.row(i):0,rem=N-i,mx=len;if(V.b&&C.censor[i])mx=std::max(mx,rem);
  if(S0&&!S0->T.empty())mx=std::max<U>(mx,S0->T.back().l);
  R v=one(),copy=i&&V.b?rt(ov,V.b,V.T):R{};U d0=i?intervals(i,C.K):0,h=0;
  for(U l=1;l<=mx;l++){
   v=mp(v,V.inv[i+l-1]);
   if(l<=len)F[(i+l)%P]=ap(F[(i+l)%P],mp(rt(copy,C.get(i,l),d0),v));
   if(S0)while(h<S0->T.size()&&S0->T[h].l==l){
    auto&e=S0->T[h++];R q=mp(mp(sv,e.p),v);if(e.censor)tail=ap(tail,q);else F[(i+l)%P]=ap(F[(i+l)%P],q);
   }
   if(V.b&&l==rem&&C.censor[i])tail=ap(tail,mp(rt(copy,C.censor[i],d0),v));
  }
 }
 R f=ap(F[N%P],tail);
 if(scmp(f.lo,Z.hi)>0||scmp(Z.lo,f.hi)>0)throw Halt("forward/backward evidence enclosure");
 SIOPosterior out;out.backward=Z;out.forward=f;out.active=oldn;out.terms=termn;out.named_scratch=checked(named);
 out.backward_seconds=back;out.forward_seconds=elapsed(t);out.total_seconds=elapsed(start);return out;
}
extern "C" void* sio_prepare(const void*raw,U n,U depth,U arena,U K,U a,U b,U memory,double seconds,SIOPlan*out,int*rc)noexcept{
 try{if(!out||!rc)return nullptr;*rc=-1;auto q=std::make_unique<SIHandle>(raw,n,depth,arena,K,a,b,memory,seconds);*out=q->plan;*rc=0;return q.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_free(void*h)noexcept{delete static_cast<SIHandle*>(h);}
extern "C" int sio_score(void*h,const void*ns,U n,U ga,U gb,I fee,double seconds,SIOScore*out)noexcept{
 try{
  if(!h||!out)return -1;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);Head H=A.head(ns,n);Combined V(A.raw,A.inv,*A.C,H,A.a,A.b);
  auto x=V.score(ga,gb,t,seconds);R z=feeR(divideR(x.raw,A.baseline.raw),fee);
  *out={x.raw,z,x.complete,x.tail,sign(z),0,x.terms,x.ring,elapsed(t)};return 0;
 }catch(...){return 2;}
}
extern "C" int sio_oracle(void*h,const void*ns,U n,I fee,double seconds,SIOOracle*out)noexcept{
 try{
  if(!h||!out)return -1;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);Head H=A.head(ns,n);Combined V(A.raw,A.inv,*A.C,H,A.a,A.b);
  S z=feeS(ds(V.oracle(t,seconds),A.baseline.raw.lo,true),fee);*out={z,scmp(z,integer(1))<=0,0,elapsed(t)};return 0;
 }catch(...){return 2;}
}
extern "C" int sio_posterior(void*h,const void*ns,U n,U ga,U gb,R*old,U oldn,R*sem,U termn,U memory,double seconds,SIOPosterior*out)noexcept{
 try{
  if(!h||!out)return -1;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);Head H=A.head(ns,n);Combined V(A.raw,A.inv,*A.C,H,A.a,A.b);
  double rem=seconds<0?-1:seconds-elapsed(t);if(seconds>=0&&rem<=0)return 2;
  *out=post(V,ga,gb,old,oldn,sem,termn,rem,memory);out->total_seconds=elapsed(t);return 0;
 }catch(...){return 2;}
}

