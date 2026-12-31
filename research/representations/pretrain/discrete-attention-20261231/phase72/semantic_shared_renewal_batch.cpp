// Exact outward batched shared PPM/COPY/semantic renewal.
// Reuses immutable SIHandle; no corpus or fitting.
#include "semantic_shared_renewal_io.cpp"
struct SIBStats{
 U candidates=0,heads=0,ports=0,passive_blocks=0,transfer_blocks=0,direct_blocks=0,
   positions=0,old_coeffs=0,inverse_steps=0,semantic_coeffs=0,propagations=0,
   transfer_cells=0,max_frontier=0,named_bytes=0;
 double packet_seconds=0,score_seconds=0,total_seconds=0;
};
struct SIBCandidate{U head,ga,gb;I fee;R old_gate,sem_gate;};
struct SIBPacket{
 std::vector<Head> H;std::vector<SIBCandidate> C;std::vector<std::vector<U>> lanes;
 U ns_bytes=0,terms=0,actives=0;
 SIBPacket(const std::string&z,U N,U expected){
  if(z.size()<20||z.compare(0,4,"SIB1"))throw Halt("batch magic");size_t p=4;
  U nh=le(z,p,8),nc=le(z,p,8);if(!nh||!nc||nc!=expected||nh>nc||nh>(z.size()-p)/8)throw Halt("batch count");
  for(U h=0;h<nh;h++){
   U len=le(z,p,8);if(len>z.size()-p)throw Halt("batch NSL frame");
   H.emplace_back(z.substr(p,len),N);p+=len;ns_bytes=checked(W(ns_bytes)+len);
   terms=checked(W(terms)+H.back().terms);actives=checked(W(actives)+H.back().A.size());
  }
  if(nc>(z.size()-p)/28)throw Halt("batch candidate frame");lanes.resize(nh);
  for(U k=0;k<nc;k++){
   U h=le(z,p,4),ga=le(z,p,8),gb=le(z,p,8);I fee=signed_le(le(z,p,8));
   if(h>=nh||(!ga&&!gb)||W(ga)+gb>UINT64_MAX)throw Halt("batch gate/head");
   U G=ga+gb;C.push_back({h,ga,gb,fee,rt(one(),ga,G),rt(one(),gb,G)});lanes[h].push_back(k);
  }
  if(p!=z.size())throw Halt("batch trailing");
 }
};
// Ring at cut c contains OLD outgoing arcs only; semantic complete arcs
// are delayed directly to their declared destination port.
struct SIBEngine{
 const SIHandle&A;const SIBPacket&Q;const CopyIndex&C;const U N,B,P;
 const Clock::time_point start;const double sec;const U cap;const int route;
 R literal,copy;
 SIBStats st;
 std::vector<UI> ports;
 std::vector<std::vector<std::pair<U,U>>> active;
 std::vector<R> F,tail,injection,z,oldz,semz;
 U retained=0,high=0;
 SIBEngine(const SIHandle&a,const SIBPacket&q,U memory,double seconds,int mode,Clock::time_point t):
  A(a),Q(q),C(*a.C),N(a.raw.size()),B(q.C.size()),P(std::max<U>(1,C.K)+1),
  start(t),sec(seconds),cap(memory),route(mode){
  if(route<0||route>2)throw Halt("batch route");
  if(!A.a||W(A.a)+A.b>UINT64_MAX)throw Halt("old gate");
  literal=rt(one(),A.a,A.a+A.b);copy=rt(one(),A.b,A.a+A.b);
  ports.push_back(UI(N));
  for(U h=0;h<Q.H.size();h++){
   bool use=false;for(U k:Q.lanes[h])if(Q.C[k].gb){use=true;break;}
   if(!use)continue;
   for(const auto&L:Q.H[h].A){
    ports.push_back(L.pos);
    for(const auto&e:L.T)if(!e.censor)ports.push_back(UI(U(L.pos)+e.l));
   }
  }
  std::sort(ports.begin(),ports.end());ports.erase(std::unique(ports.begin(),ports.end()),ports.end());
  // Named retained payload: parsed headers/terms/launch records, candidate/lane,
  // port vector/active records, ring and port injections. Allocator and input
  // packet copies/temporary sort capacity are charged separately by caller.
  W base=W(sizeof(R))*(W(P)*B+W(ports.size())*B+4*W(B))
    +W(ports.size())*(sizeof(UI)+sizeof(std::vector<std::pair<U,U>>))
    +W(Q.actives)*(sizeof(Launch)+sizeof(std::pair<U,U>))
    +W(Q.terms)*(sizeof(Term)+sizeof(std::pair<U,const Term*>))+W(Q.H.size())*(sizeof(Head)+sizeof(std::vector<U>))
    +W(B)*(sizeof(SIBCandidate)+sizeof(U));
  if(base>cap||base>SIZE_MAX)throw Halt("batch named scratch");
  retained=checked(base);st.named_bytes=retained;
  active.resize(ports.size());
  for(U h=0;h<Q.H.size();h++){
   bool use=false;for(U k:Q.lanes[h])if(Q.C[k].gb){use=true;break;}
   if(!use)continue;
   for(U j=0;j<Q.H[h].A.size();j++){
    U p=port(Q.H[h].A[j].pos);active[p].push_back({h,j});
   }
  }
  F.resize(size_t(W(P)*B));tail.resize(B);injection.resize(size_t(W(ports.size())*B));
  z.resize(B);oldz.resize(B);semz.resize(B);
  for(U k=0;k<B;k++)F[k]=one();
  st.candidates=B;st.heads=Q.H.size();st.ports=ports.size();
 }
 U port(U p)const{
  auto it=std::lower_bound(ports.begin(),ports.end(),UI(p));
  if(it==ports.end()||*it!=p)throw Halt("semantic destination port");return U(it-ports.begin());
 }
 U extent(U i)const{return std::max<U>(1,A.b?C.row(i):0);}
 bool censor(U i)const{return A.b&&C.censor[i];}
 U cextent(U i)const{return censor(i)?N-i:0;}
 void count(U&x,U n=1){x=checked(W(x)+n);}
 // For each position build old coefficients once. Literal and matching length1
 // COPY are summed (same destination). Also provide shared inverse spans to
 // semantic callback. All coefficients are nonnegative outward intervals.
 template<class Old,class Sem>void coefficients(U i,U semantic_max,Old emit,Sem sem){
  U len=A.b?C.row(i):0,rem=N-i,mx=std::max<U>({len,cextent(i),semantic_max});
  R first=i?literal:one();R v=one();U d0=i?intervals(i,C.K):0;
  if(!len) {emit(1,false,first);count(st.old_coeffs);}
  for(U l=1;l<=mx;l++){
   v=mp(v,A.inv[i+l-1]);count(st.inverse_steps);
   if(l<=len){
    if(!d0)throw Halt("COPY source count");
    R c=mp(rt(copy,C.get(i,l),d0),v);if(l==1)c=ap(first,c);
    emit(l,false,c);count(st.old_coeffs);
   }
   if(censor(i)&&l==rem){
    if(!d0)throw Halt("COPY censor denominator");
    emit(l,true,mp(rt(copy,C.censor[i],d0),v));count(st.old_coeffs);
   }
   if(l<=semantic_max)sem(l,v);
  }
 }
 void push(R*dest,const R*mass,U lanes,R coef){
  if(!coef.hi.m)return;
  U ops=0;
  for(U k=0;k<lanes;k++)if(mass[k].hi.m){
   dest[k]=ap(dest[k],mp(mass[k],coef));++ops;
  }
  count(st.propagations,ops);
 }
 void propagate_old(U i,std::vector<R>&ring,std::vector<R>&tails,std::vector<R>&scratch,U lanes){
  R*cur=&ring[size_t((i%P)*lanes)];
  for(U k=0;k<lanes;k++){scratch[k]=cur[k];cur[k]={};}
  coefficients(i,0,[&](U l,bool c,R w){
   R*dst=c?tails.data():&ring[size_t(((i+l)%P)*lanes)];push(dst,scratch.data(),lanes,w);
  },[](U,R){});
 }
 // Actual support-only frontier width: old COPY complete matching lengths
 // contiguous 1..row(i); literal length1 even when no COPY.
 struct Support{U hi,edges,win,wout;};
 Support support(U c,U d)const{
  U h=std::max(high,c);W E=0;
  for(U i=c;i<d;i++){checktime(start,sec);h=std::max(h,i+extent(i));E+=extent(i)+censor(i);}
  if(h>N||h<d)throw Halt("old frontier");
  U wi=std::max(high,c)-c+1,wo=h-d+1;
  if(wi>=P||wo>=P)throw Halt("frontier width");
  return {h,checked(E),wi,wo};
 }
 W transfer_scratch(const Support&s)const{
  return W(sizeof(R))*(W(P)*s.win+2*W(s.win)+W(s.win)*B);
 }
 bool choose_transfer(const Support&s)const{
  if(route==1)return false;
  if(W(retained)+transfer_scratch(s)>cap)return false;
  if(route==2)return true;
  // Named scalar work: one shared coeff build either arm; direct dense
  // upper B*E, transfer basis E*win + application B*win*(wout+1),
  // initialization/copy proxy explicitly included. Actual zero skips may
  // favor direct; this is not a measured wall guarantee.
  W direct=W(B)*s.edges;
  W trans=W(s.win)*s.edges+W(B)*s.win*(s.wout+1)
       +W(P)*s.win+W(B)*(P+s.win+s.wout);
  return trans<direct;
 }
 void passive(U c,U d){
  if(c>=d)return;count(st.passive_blocks);Support s=support(c,d);
  st.max_frontier=std::max<U>(st.max_frontier,std::max(s.win,s.wout));
  if(!choose_transfer(s)){
   if(route==2&&W(retained)+transfer_scratch(s)>cap)throw Halt("forced transfer scratch");
   for(U i=c;i<d;i++){checktime(start,sec);propagate_old(i,F,tail,z,B);}
   count(st.direct_blocks);
  }else{
   U w=s.win;W scratch=transfer_scratch(s);
   st.named_bytes=std::max(st.named_bytes,checked(W(retained)+scratch));
   std::vector<R> T(size_t(W(P)*w)),Ttail(w),Tz(w),X(size_t(W(w)*B));
   // Every basis input starts at its actual pending destination.
   for(U j=0;j<w;j++)T[size_t(((c+j)%P)*w+j)]=one();
   for(U i=c;i<d;i++){checktime(start,sec);propagate_old(i,T,Ttail,Tz,w);}
   for(U j=0;j<w;j++)for(U k=0;k<B;k++)X[size_t(j*B+k)]=F[size_t(((c+j)%P)*B+k)];
   std::fill(F.begin(),F.end(),R{});
   for(U j=0;j<s.wout;j++){
    R*dst=&F[size_t(((d+j)%P)*B)];
    const R*row=&T[size_t(((d+j)%P)*w)];
    for(U u=0;u<w;u++){checktime(start,sec);push(dst,&X[size_t(u*B)],B,row[u]);}
   }
   for(U u=0;u<w;u++)push(tail.data(),&X[size_t(u*B)],B,Ttail[u]);
   count(st.transfer_cells,checked(W(w)*(s.wout+1)));count(st.transfer_blocks);
  }
  high=s.hi;count(st.positions,d-c);
 }
 struct NativeTerm{U h;const Term*e;};
 void process_port(U k){
  U i=ports[k];R*cur=&F[size_t((i%P)*B)];R*inj=&injection[size_t(k*B)];
  for(U j=0;j<B;j++){cur[j]=ap(cur[j],inj[j]);inj[j]={};}
  if(i==N)return;
  for(U j=0;j<B;j++){oldz[j]=cur[j];semz[j]={};cur[j]={};}
  std::vector<NativeTerm> terms;
  U maxspan=0;
  for(auto [h,j]:active[k]){
   const auto&L=Q.H[h].A[j];
   for(U p:Q.lanes[h])if(Q.C[p].gb){
    R v=oldz[p];oldz[p]=mp(v,Q.C[p].old_gate);semz[p]=mp(v,Q.C[p].sem_gate);
   }
   for(const auto&e:L.T){terms.push_back({h,&e});maxspan=std::max<U>(maxspan,e.l);}
  }
  std::sort(terms.begin(),terms.end(),[](const NativeTerm&a,const NativeTerm&b){return a.e->l<b.e->l;});
  U j=0;
  coefficients(i,maxspan,[&](U l,bool c,R w){
   R*dst=c?tail.data():&F[size_t(((i+l)%P)*B)];push(dst,oldz.data(),B,w);
  },[&](U l,R v){
   while(j<terms.size()&&terms[j].e->l==l){
    const auto&t=terms[j++];R w=mp(t.e->p,v);
    R*dst=t.e->censor?tail.data():&injection[size_t(port(i+l)*B)];
    count(st.semantic_coeffs);U ops=0;
    for(U p:Q.lanes[t.h])if(semz[p].hi.m&&w.hi.m){dst[p]=ap(dst[p],mp(semz[p],w));++ops;}
    count(st.propagations,ops);
   }
  });
  if(j!=terms.size())throw Halt("semantic term traversal");
  high=std::max(high,i+extent(i));count(st.positions);
 }
 void run(SIOScore*out){
  auto t=Clock::now();U c=0;
  for(U k=0;k<ports.size();k++){
   checktime(start,sec);U p=ports[k];passive(c,p);process_port(k);c=p+1;
  }
  if(st.positions!=N)throw Halt("batch position coverage");
  U old_events=0;if(A.b){old_events=C.nz;for(U i=0;i<N;i++)if(C.censor[i])count(old_events);}
  for(U k=0;k<B;k++){
   R complete=F[size_t((N%P)*B+k)],r=ap(complete,tail[k]);
   R rel=feeR(divideR(r,A.baseline.raw),Q.C[k].fee);
   U terms=old_events;if(Q.C[k].gb)terms=checked(W(terms)+Q.H[Q.C[k].head].terms);
   out[k]={r,rel,complete,tail[k],sign(rel),0,terms,checked(W(P)*sizeof(R)),0.};
  }
  st.score_seconds=elapsed(t);st.total_seconds=elapsed(start);
  for(U k=0;k<B;k++)out[k].seconds=st.total_seconds;
 }
};
extern "C" int sio_batch(void*h,const void*packet,U n,U count,U memory,double seconds,int route,SIOScore*out,SIBStats*stats)noexcept{
 try{
  if(!h||!packet||!out||!stats||!count)return -1;auto t=Clock::now();auto&A=*static_cast<SIHandle*>(h);
  SIBPacket Q(std::string(static_cast<const char*>(packet),size_t(n)),A.raw.size(),count);
  SIBEngine E(A,Q,memory,seconds,route,t);E.st.packet_seconds=elapsed(t);E.run(out);*stats=E.st;return 0;
 }catch(...){return 2;}
}
