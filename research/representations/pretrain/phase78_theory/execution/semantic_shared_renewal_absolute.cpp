// Absolute-gauge shared literal/COPY/semantic scorer, exact positive
// run-length range additions and cyclic lazy frontier. No data/fit.
#include "semantic_shared_renewal_batch.cpp"
struct ARStats{
 U candidates=0,heads=0,ports=0,positions=0,copy_records=0,runs=0,range_runs=0,range_nodes=0,
   structural_push_adds=0,structural_leaf_merges=0,preflight_ops=0,direct_proxy=0,range_proxy=0,
   actual_products=0,actual_adds=0,actual_pushes=0,actual_merges=0,old_coeffs=0,semantic_coeffs=0,named_bytes=0,route=0;
 double packet_seconds=0,preflight_seconds=0,score_seconds=0,total_seconds=0;
};
static W aradd(W a,W b){if(b>~W(0)-a)throw Halt("range bound");return a+b;}
static W armul(W a,W b){if(a&&b>~W(0)/a)throw Halt("range bound");return a*b;}
static U arpow(U K){U p=1;while(p<=K){if(p>UINT64_MAX/2)throw Halt("range ring");p*=2;}return p;}
template<class Fn>static void arcover(U P,U begin,U len,Fn fn){
 if(!len||len>=P)throw Halt("range extent");
 auto one=[&](U l,U r){l+=P;r+=P;while(l<r){if(l&1)fn(l++);if(r&1)fn(--r);l/=2;r/=2;}};
 U b=begin%P,k=std::min(len,P-b);one(b,b+k);if(k<len)one(0,len-k);
}
static U arnodes(U P,U b,U l){U n=0;arcover(P,b,l,[&](U){++n;});return n;}
struct AREngine{
 const SIHandle&A;const SIBPacket&Q;const CopyIndex&C;
 const U N,B,P;const Clock::time_point start;const double sec;const U cap;const int requested;
 ARStats st;
 R oldliteral,copy;
 std::vector<UI> ports;
 std::vector<std::vector<std::pair<U,U>>> active;
 std::vector<R> F,inj,tail,z,oldz,semz,work,lazy;
 std::vector<uint8_t> live;
 bool use_range=false;
 U fixed=0,posport=0;
 AREngine(const SIHandle&a,const SIBPacket&q,U memory,double seconds,int route,Clock::time_point t):
 A(a),Q(q),C(*a.C),N(a.raw.size()),B(q.C.size()),P(arpow(A.b?std::max<U>(1,C.K):1)),start(t),sec(seconds),cap(memory),requested(route){
  if(!A.a||W(A.a)+A.b>UINT64_MAX||route<0||route>2)throw Halt("range scope");
  oldliteral=rt(one(),A.a,A.a+A.b);copy=rt(one(),A.b,A.a+A.b);
  ports.push_back(UI(N));
  for(U h=0;h<Q.H.size();h++){
   if(!used(h))continue;
   for(const auto&L:Q.H[h].A){ports.push_back(L.pos);for(const auto&e:L.T)if(!e.censor)ports.push_back(UI(U(L.pos)+e.l));}
  }
  std::sort(ports.begin(),ports.end());ports.erase(std::unique(ports.begin(),ports.end()),ports.end());
  W base=armul(sizeof(R),aradd(aradd(armul(P,B),armul(ports.size(),B)),armul(5,B)));
  base=aradd(base,armul(ports.size(),sizeof(UI)+sizeof(std::vector<std::pair<U,U>>)));
  base=aradd(base,armul(Q.actives,sizeof(Launch)+sizeof(std::pair<U,U>)));
  base=aradd(base,armul(Q.terms,sizeof(Term)));
  base=aradd(base,armul(Q.H.size(),sizeof(Head)+sizeof(std::vector<U>)));
  base=aradd(base,armul(B,sizeof(SIBCandidate)+sizeof(U)));
  if(base>cap||base>SIZE_MAX)throw Halt("absolute batch named");
  fixed=checked(base);
  W tree=aradd(armul(armul(2,P),armul(B,sizeof(R))),armul(2,P));
  bool fits=aradd(base,tree)<=cap&&aradd(base,tree)<=SIZE_MAX;
  if(requested==2&&!fits)throw Halt("forced range named");
  // Single lane cannot robustly amortize an extra full count scan even
  // under maximal arithmetic savings; direct run route avoids that probe.
  if(A.b&&fits&&(requested==2||requested==0&&B>1)){
   if(aradd(base,armul(2,P))>cap)throw Halt("range preflight memory");
   preflight();
   W saving=st.direct_proxy>st.range_proxy?W(B)*(st.direct_proxy-st.range_proxy):0;
   use_range=requested==2||saving>st.preflight_ops;
  }
  st.route=use_range?2:1;st.named_bytes=checked(aradd(base,use_range?tree:0));
  st.candidates=B;st.heads=Q.H.size();st.ports=ports.size();
  active.resize(ports.size());
  for(U h=0;h<Q.H.size();h++)if(used(h))for(U j=0;j<Q.H[h].A.size();j++)active[port(Q.H[h].A[j].pos)].push_back({h,j});
  F.resize(size_t(W(P)*B));inj.resize(size_t(W(ports.size())*B));tail.resize(B);
  z.resize(B);oldz.resize(B);semz.resize(B);work.resize(B);
  if(use_range){lazy.resize(size_t(W(2)*P*B));live.resize(size_t(2*P));}
  for(U k=0;k<B;k++)F[k]=one();
 }
 bool used(U h)const{for(U k:Q.lanes[h])if(Q.C[k].gb)return true;return false;}
 U port(U p)const{
  auto it=std::lower_bound(ports.begin(),ports.end(),UI(p));if(it==ports.end()||*it!=p)throw Halt("semantic port");return U(it-ports.begin());
 }
 void inc(U&x,U n=1){x=checked(W(x)+n);}
 // Count runs exactly from actual donor-count rows. Monotonicity is
 // useful but equality compression is valid for any positive sequence.
 template<class Fn>void runs(U i,Fn fn)const{
  U L=A.b?C.row(i):0;
  for(U l=1;l<=L;){
   U q=C.get(i,l),r=l+1;if(!q)throw Halt("COPY run support");
   while(r<=L&&C.get(i,r)==q){++r;if((r&4095)==0)checktime(start,sec);}
   fn(l,r-l,q);l=r;
  }
 }
 void preflight(){
  auto t=Clock::now();std::vector<uint8_t> has(size_t(2*P));U depth=0;for(U x=P;x>1;x/=2)++depth;
  U records=0,rs=0,range_runs=0,nodes=0,ps=0,merges=0,treeops=0,probe=0;
  for(U i=0;i<=N;i++){
   checktime(start,sec);U slot=i%P,x=1;
   for(U d=depth;d>0;--d){
    ++probe;if(has[x]){has[2*x]=has[2*x+1]=1;has[x]=0;inc(ps,2);inc(probe,2);}
    x=2*x+((slot>>(d-1))&1);
   }
   if(has[x]){++merges;has[x]=0;}
   if(i==N)break;
   runs(i,[&](U l,U len,U){
    inc(records,len);++rs;inc(probe,len);
    U m=arnodes(P,i+l,len);inc(probe,m);
    if(m<len){++range_runs;inc(nodes,m);inc(treeops,m);arcover(P,i+l,len,[&](U j){has[j]=1;});inc(probe,m);}
    else inc(treeops,len);
   });
  }
  st.copy_records=records;st.direct_proxy=records;st.range_proxy=checked(W(treeops)+ps+merges);
  st.structural_push_adds=ps;st.structural_leaf_merges=merges;st.preflight_ops=probe;
  st.preflight_seconds=elapsed(t);
  if(records!=C.nz)throw Halt("COPY run count");
 }
 bool addvec(R*dst,const R*src){
  bool any=false;for(U k=0;k<B;k++)if(src[k].hi.m){dst[k]=ap(dst[k],src[k]);any=true;inc(st.actual_adds);}
  return any;
 }
 void weight(const std::vector<R>&src,R w){
  for(U k=0;k<B;k++)if(src[k].hi.m&&w.hi.m){work[k]=mp(src[k],w);inc(st.actual_products);}else work[k]={};
 }
 void addnode(U j){
  if(addvec(&lazy[size_t(j*B)],work.data()))live[j]=1;
 }
 void lazy_push(U j){
  if(!live[j])return;
  R*src=&lazy[size_t(j*B)];
  if(addvec(&lazy[size_t(2*j*B)],src))live[2*j]=1;
  if(addvec(&lazy[size_t((2*j+1)*B)],src))live[2*j+1]=1;
  std::fill(src,src+B,R{});live[j]=0;inc(st.actual_pushes);
 }
 void consume(U i){
  R*cur=&F[size_t((i%P)*B)];
  for(U k=0;k<B;k++){z[k]=cur[k];cur[k]={};}
  if(use_range){
   U slot=i%P,j=1,depth=0;for(U x=P;x>1;x/=2)++depth;
   for(U d=depth;d>0;--d){lazy_push(j);j=2*j+((slot>>(d-1))&1);}
   if(live[j]){R*src=&lazy[size_t(j*B)];addvec(z.data(),src);std::fill(src,src+B,R{});live[j]=0;inc(st.actual_merges);}
  }
  if(posport<ports.size()&&ports[posport]==i){
   R*src=&inj[size_t(posport*B)];addvec(z.data(),src);std::fill(src,src+B,R{});
  }
 }
 void step(U i){
  consume(i);
  oldz=z;std::fill(semz.begin(),semz.end(),R{});
  bool at=posport<ports.size()&&ports[posport]==i;
  if(at)for(auto [h,j]:active[posport]){
   for(U p:Q.lanes[h])if(Q.C[p].gb){
    R q=oldz[p];oldz[p]=mp(q,Q.C[p].old_gate);semz[p]=mp(q,Q.C[p].sem_gate);inc(st.actual_products,2);
   }
  }
  // Absolute causal byte probability, no inverse span on COPY/native.
  R literal=pm(divideR(one(),A.inv[i]));if(i)literal=mp(literal,oldliteral);
  weight(oldz,literal);addvec(&F[size_t(((i+1)%P)*B)],work.data());inc(st.old_coeffs);
  U d0=i&&A.b?intervals(i,C.K):0;
  runs(i,[&](U l,U len,U count){
   if(!d0)throw Halt("COPY run denominator");
   R coef=rt(copy,count,d0);weight(oldz,coef);inc(st.old_coeffs);inc(st.runs);inc(st.copy_records,len);
   U m=use_range?arnodes(P,i+l,len):len;
   if(use_range&&m<len){inc(st.range_runs);inc(st.range_nodes,m);arcover(P,i+l,len,[&](U j){addnode(j);});}
   else for(U j=l;j<l+len;j++){addvec(&F[size_t(((i+j)%P)*B)],work.data());if((j&4095)==0)checktime(start,sec);}
  });
  if(A.b&&C.censor[i]){
   if(!d0)throw Halt("COPY censor denominator");weight(oldz,rt(copy,C.censor[i],d0));addvec(tail.data(),work.data());inc(st.old_coeffs);
  }
  if(at){
   for(auto [h,j]:active[posport]){
    const auto&L=Q.H[h].A[j];
    for(const auto&e:L.T){
     R*dst=e.censor?tail.data():&inj[size_t(port(i+e.l)*B)];inc(st.semantic_coeffs);
     for(U p:Q.lanes[h])if(Q.C[p].gb&&semz[p].hi.m&&e.p.hi.m){
      dst[p]=ap(dst[p],mp(semz[p],e.p));inc(st.actual_products);inc(st.actual_adds);
     }
    }
   }++posport;
  }
  ++st.positions;
 }
 void run(SIOScore*out){
  auto t=Clock::now();
  // copy_records from preflight is a structural forecast, reset before
  // actual measured score scan.
  st.copy_records=0;
  for(U i=0;i<N;i++){checktime(start,sec);step(i);}
  consume(N);
  if(st.positions!=N||A.b&&st.copy_records!=C.nz)throw Halt("absolute coverage");
  if(use_range&&std::any_of(live.begin(),live.end(),[](uint8_t x){return x;}))throw Halt("unconsumed range frontier");
  U oldterms=A.b?C.nz:0;if(A.b)for(U i=0;i<N;i++)if(C.censor[i])inc(oldterms);
  for(U k=0;k<B;k++){
   R complete=mp(z[k],A.plan.base_inverse),pending=mp(tail[k],A.plan.base_inverse),raw=ap(complete,pending);
   R rel=feeR(divideR(raw,A.baseline.raw),Q.C[k].fee);
   U terms=oldterms;
   if(Q.C[k].gb)terms=checked(W(terms)+Q.H[Q.C[k].head].terms);
   out[k]={raw,rel,complete,pending,sign(rel),0,terms,checked(W(P)*sizeof(R)),0.};
  }
  st.score_seconds=elapsed(t);st.total_seconds=elapsed(start);for(U k=0;k<B;k++)out[k].seconds=st.total_seconds;
 }
};
extern "C" int sio_absolute_batch(void*h,const void*packet,U n,U count,U memory,double seconds,int route,SIOScore*out,ARStats*stats)noexcept{
 try{
  if(!h||!packet||!out||!stats||!count)return -1;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);
  SIBPacket Q(std::string(static_cast<const char*>(packet),size_t(n)),A.raw.size(),count);double packet_s=elapsed(t);
  AREngine E(A,Q,memory,seconds,route,t);E.st.packet_seconds=packet_s;E.run(out);*stats=E.st;return 0;
 }catch(...){return 2;}
}
