// Certified sparse all-use candidate screening by reference Doob cones.
// Same literal/COPY/NSL law as SIO. No data, no fit.
#include "semantic_shared_renewal_io.cpp"
struct DBPair{R lower{},upper{};}; // virtual endpoint models, not one R
struct DBHull{S lower{},upper{};}; // one-sided ratio bounds to different refs
static DBPair dbone(){return {one(),one()};}
static DBPair dbplus(DBPair a,DBPair b){return {ap(a.lower,b.lower),ap(a.upper,b.upper)};}
static DBPair dbtimes(DBPair a,R b){return {mp(a.lower,b),mp(a.upper,b)};}
static DBPair dbrat(DBPair a,U n,U d){return {rt(a.lower,n,d),rt(a.upper,n,d)};}
static DBPair dbnative(DBPair a,R p,R v){
 return {mp(mp(a.lower,R{p.lo,p.lo}),v),mp(mp(a.upper,R{p.hi,p.hi}),v)};
}
static DBHull dbhull(DBHull a,DBHull b){
 return {scmp(a.lower,b.lower)<=0?a.lower:b.lower,scmp(a.upper,b.upper)>=0?a.upper:b.upper};
}
static DBHull dbsum(DBHull a,DBHull b){return {ss(add(a.lower,b.lower,false)),au(a.upper,b.upper)};}
static DBHull dbscale(DBHull a,DBPair b){return {ss(mul(a.lower,b.lower.lo,false)),mu(a.upper,b.upper.hi)};}
static DBHull dbscalar(DBHull a,R b){return {ss(mul(a.lower,b.lo,false)),mu(a.upper,b.hi)};}
static DBHull dbgate(DBHull a,U n,U d){return {ss(ratio(a.lower,n,d,false)),ru(a.upper,n,d)};}
static DBHull dbdivide(DBHull a,DBPair b){return {ds(a.lower,b.lower.hi,false),ds(a.upper,b.upper.lo,true)};}
static bool dbsame(S a,S b){return a.m==b.m&&a.e==b.e;}
static bool dbsame(R a,R b){return dbsame(a.lo,b.lo)&&dbsame(a.hi,b.hi);}
static W dbmul(W a,W b){if(a&&b>~W(0)/a)throw Halt("Doob named width");return a*b;}
static W dbadd(W a,W b){if(b>~W(0)-a)throw Halt("Doob named width");return a+b;}
struct DBPrep{
 R raw{},relative{};U bytes=0,active=0,terms=0,old_coeffs=0,inverse_steps=0,named=0;
 double seconds=0;
};
struct DBScore{
 R raw{},relative_paid{};int32_t sign=2;uint32_t mode=0;
 U changed=0,unchanged_blocks=0,skipped=0,old_coeffs=0,semantic_coeffs=0,hull_queries=0,segments=0,named_scratch=0;
 double seconds=0;
};
struct DBReference{
 const SIHandle&A;const CopyIndex&C;const U N,ga,gb,G,T;
 Head H;
 std::vector<DBPair>B,O;
 std::vector<R>P;
 DBPrep stats{};
 DBReference(const SIHandle&a,Head&&h,U x,U y,U memory,double sec,Clock::time_point t):
   A(a),C(*a.C),N(a.raw.size()),ga(x),gb(y),G(x+y),T(a.a+a.b),H(std::move(h)){
  if(!ga||W(ga)+gb>UINT64_MAX||!A.a||W(A.a)+A.b>UINT64_MAX)throw Halt("positive reference reserve");
  // Keep all beta and unscaled old aggregate interval lanes, one inverse
  // prefix product; NSL packet bytes/allocator/immutable SIHandle separate.
  W named=dbadd(dbmul(N+1,2*sizeof(DBPair)+sizeof(R)),dbmul(H.A.size(),sizeof(Launch)));
  named=dbadd(named,dbmul(H.terms,sizeof(Term)));
  if(named>memory||named>SIZE_MAX)throw Halt("Doob reference named payload");
  B.resize(N+1);O.resize(N);P.resize(N+1);P[0]=one();
  for(U i=0;i<N;i++){checktime(t,sec);P[i+1]=mp(P[i],A.inv[i]);}
  B[N]=dbone();U k=H.A.size();
  for(U i=N;i>0;){
   --i;checktime(t,sec);const Launch*L=nullptr;
   if(k&&H.A[k-1].pos==i){--k;if(gb)L=&H.A[k];}
   DBPair old{};
   each_old(i,[&](U j,R w){old=dbplus(old,dbtimes(B[j],w));++stats.old_coeffs;},stats.inverse_steps,t,sec);
   O[i]=old;
   if(L){
    DBPair sv{};
    for(const auto&e:L->T)if(e.p.hi.m){
     DBPair z=dbnative(B[i+e.l],e.p,span(i,e.l));
     sv=dbplus(sv,z);
    }
    B[i]=dbplus(dbrat(old,ga,G),dbrat(sv,gb,G));
   }else B[i]=old;
   if(!B[i].lower.lo.m||!B[i].upper.lo.m)throw Halt("positive reference suffix");
  }
  stats.raw=rr({B[0].lower.lo,B[0].upper.hi});stats.relative=divideR(stats.raw,A.baseline.raw);
  stats.bytes=N;stats.active=gb?H.A.size():0;stats.terms=gb?H.terms:0;stats.named=checked(named);stats.seconds=elapsed(t);
 }
 R span(U i,U l)const{
  if(!l||i>N||l>N-i)throw Halt("span");
  return divideR(P[i+l],P[i]);
 }
 // Relative literal/COPY complete and strict tails, merged at terminal N.
 // Each boundary advance strictly positive length; strict censor has
 // continuation 1 at N, same as complete for whole raw evidence only.
 template<class Emit>void each_old(U i,Emit emit,U&steps,Clock::time_point t,double sec)const{
  if(i>=N)throw Halt("old row");
  emit(i+1,i?rt(one(),A.a,T):one());
  U len=A.b?C.row(i):0,rem=N-i,mx=len;
  bool cens=A.b&&C.censor[i];if(cens)mx=std::max(mx,rem);
  if(!mx)return;
  U d0=i?intervals(i,C.K):0;if(!d0)throw Halt("COPY denominator");
  R v=one(),copy=rt(one(),A.b,T);
  for(U l=1;l<=mx;l++){
   v=mp(v,A.inv[i+l-1]);steps++;
   if(l<=len)emit(i+l,mp(rt(copy,C.get(i,l),d0),v));
   if(cens&&l==rem)emit(N,mp(rt(copy,C.censor[i],d0),v));
   if((l&4095)==0)checktime(t,sec);
  }
 }
};
struct DBSeg{U l,r;DBHull v;};
// Backward append disjoint constant envelopes. Both coordinates refer
// to different virtual endpoint models; do not assert lower<=upper here.
struct DBStore{
 U base=1,maxseg,queries=0;
 std::vector<DBSeg>Sg;
 std::vector<DBHull>T;
 explicit DBStore(U n):maxseg(n){
  if(!n)throw Halt("segments");
  while(base<n){if(base>UINT64_MAX/2)throw Halt("segment width");base*=2;}
  Sg.reserve(n);T.resize(size_t(dbmul(2,base)));
 }
 static W payload(U n){
  W b=1;while(b<n)b*=2;
  return dbadd(dbmul(n,sizeof(DBSeg)),dbmul(2*b,sizeof(DBHull)));
 }
 void append(U l,U r,DBHull v){
  if(l>=r||Sg.size()>=maxseg||!Sg.empty()&&Sg.back().l!=r)throw Halt("segment partition");
  U j=base+Sg.size();Sg.push_back({l,r,v});T[j]=v;
  // Only query assigned leaves. Partial parent may include zero-filled
  // unassigned slots but no queried canonical node contains such slots.
  while(j>1){j/=2;T[j]=dbhull(T[2*j],T[2*j+1]);}
 }
 U index(U p)const{
  U lo=0,hi=Sg.size();
  while(lo<hi){U m=lo+(hi-lo)/2;if(Sg[m].l>p)lo=m+1;else hi=m;}
  if(lo==Sg.size()||p>=Sg[lo].r)throw Halt("unprocessed future position");return lo;
 }
 DBHull point(U p){++queries;return Sg[index(p)].v;}
 DBHull range(U l,U r){
  if(l>=r)throw Halt("empty hull");++queries;
  U a=base+index(r-1),b=base+index(l)+1;DBHull z{};bool have=false;
  auto add=[&](U j){if(!have){z=T[j];have=true;}else z=dbhull(z,T[j]);};
  while(a<b){if(a&1)add(a++);if(b&1)add(--b);a/=2;b/=2;}
  if(!have)throw Halt("empty segment tree");return z;
 }
};
struct DBChange{U i;const Launch*L;};
static bool dbsame_row(const Launch*a,const Launch*b,U ga,U G,U gb,U H){
 if(!a||!b)return a==b;
 if(W(ga)*H!=W(gb)*G||a->T.size()!=b->T.size())return false;
 for(U j=0;j<a->T.size();j++){
  auto&x=a->T[j];auto&y=b->T[j];
  if(x.l!=y.l||x.censor!=y.censor||!dbsame(x.p,y.p))return false;
 }return true;
}
struct DBEngine{
 const DBReference&A;const Head&H;const U ga,gb,G,N;
 const Clock::time_point start;const double sec;const U memory;const int mode;
 DBScore st{};
 std::vector<DBChange>change;
 std::unique_ptr<DBStore>V;
 DBEngine(const DBReference&a,const Head&h,U x,U y,U mem,double s,int route,Clock::time_point t):
  A(a),H(h),ga(x),gb(y),G(x+y),N(a.N),start(t),sec(s),memory(mem),mode(route){
  if((!ga&&!gb)||W(ga)+gb>UINT64_MAX||mode<0||mode>1)throw Halt("candidate gate/mode");
  U n0=A.gb?A.H.A.size():0,n1=gb?H.A.size():0;
  W pre=dbadd(dbmul(n0+n1,sizeof(DBChange)),dbmul(H.A.size(),sizeof(Launch)));
  pre=dbadd(pre,dbmul(H.terms,sizeof(Term)));if(pre>memory)throw Halt("candidate change preflight");
  change.reserve(n0+n1);
  U j=0,k=0;
  while(j<n0||k<n1){
   checktime(start,sec);
   U p=std::min(j<n0?U(A.H.A[j].pos):N,k<n1?U(H.A[k].pos):N);
   const Launch*a=j<n0&&A.H.A[j].pos==p?&A.H.A[j++]:nullptr;
   const Launch*b=k<n1&&H.A[k].pos==p?&H.A[k++]:nullptr;
   if(!dbsame_row(a,b,A.ga,A.G,ga,G))change.push_back({p,b});
  }
  U ns=checked(W(2)*change.size()+2);
  W named=dbadd(pre,DBStore::payload(ns));
  if(named>memory||named>SIZE_MAX)throw Halt("candidate sparse named payload");
  st.named_scratch=checked(named);st.mode=mode;st.changed=change.size();
  V=std::make_unique<DBStore>(ns);V->append(N,N+1,{integer(1),integer(1)});
 }
 void skip(U l,U r){
  if(l>=r)return;checktime(start,sec);
  // All old arcs crossing r have destinations in [r,r+K).
  // Strict final censor is destination N for this consumer. Add only
  // actual crossing native arcs (long spans need no dense ring).
  U K=A.A.b?std::max<U>(1,A.C.K):1;U end=std::min<U>(N+1,r+K);
  DBHull z=V->range(r,end);
  if(A.gb){
   auto it=std::lower_bound(A.H.A.begin(),A.H.A.end(),l,[](const Launch&x,U p){return x.pos<p;});
   for(;it!=A.H.A.end()&&it->pos<r;++it){
    checktime(start,sec);
    for(const auto&e:it->T)if(e.p.hi.m&&U(it->pos)+e.l>=r)z=dbhull(z,V->point(U(it->pos)+e.l));
   }
  }
  V->append(l,r,z);++st.unchanged_blocks;st.skipped=checked(W(st.skipped)+r-l);
 }
 void edit(const DBChange&c){
  U i=c.i;const Launch*L=c.L;checktime(start,sec);DBHull old{};
  if(mode==0){
   U len=A.A.b?A.C.row(i):0;
   DBHull z=V->range(i+1,i+std::max<U>(1,len)+1);
   if(A.A.b&&A.C.censor[i])z=dbhull(z,V->point(N));
   old=dbscale(z,A.O[i]);
  }else{
   U steps=0;
   A.each_old(i,[&](U j,R w){old=dbsum(old,dbscalar(dbscale(V->point(j),A.B[j]),w));++st.old_coeffs;},steps,start,sec);
  }
  DBHull z=L?dbgate(old,ga,G):old;
  if(L)for(const auto&e:L->T)if(e.p.hi.m){
   checktime(start,sec);U j=i+e.l;
   DBPair w=dbnative(A.B[j],e.p,A.span(i,e.l));
   DBHull v=dbgate(dbscale(V->point(j),w),gb,G);
   z=dbsum(z,v);++st.semantic_coeffs;
  }
  DBHull f=dbdivide(z,A.B[i]);V->append(i,i+1,f);
 }
 DBScore run(I fee){
  U r=N;
  for(auto it=change.rbegin();it!=change.rend();++it){skip(it->i+1,r);edit(*it);r=it->i;}
  skip(0,r);DBHull z=V->point(0);
  st.raw=rr({ss(mul(A.B[0].lower.lo,z.lower,false)),mu(A.B[0].upper.hi,z.upper)});
  st.relative_paid=feeR(divideR(st.raw,A.A.baseline.raw),fee);st.sign=sign(st.relative_paid);
  st.segments=V->Sg.size();st.hull_queries=V->queries;st.seconds=elapsed(start);
  return st;
 }
};
extern "C" void* sio_doob_prepare(void*h,const void*ns,U n,U ga,U gb,U memory,double seconds,DBPrep*out,int*rc)noexcept{
 try{
  if(!h||!out||!rc)return nullptr;*rc=2;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);
  Head H=A.head(ns,n);auto P=std::make_unique<DBReference>(A,std::move(H),ga,gb,memory,seconds,t);
  *out=P->stats;*rc=0;return P.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_doob_free(void*h)noexcept{delete static_cast<DBReference*>(h);}
extern "C" int sio_doob_score(void*h,const void*ns,U n,U ga,U gb,I fee,U memory,double seconds,int mode,DBScore*out)noexcept{
 try{
  if(!h||!out)return -1;auto t=Clock::now();auto&A=*static_cast<DBReference*>(h);
  Head H=A.A.head(ns,n);DBEngine E(A,H,ga,gb,memory,seconds,mode,t);*out=E.run(fee);return 0;
 }catch(...){return 2;}
}
