// Continuous observed prefix cut ledger on retained shared SIHandle.
// Completed boundaries and strict in-flight COPY/native masses are disjoint.
#include "semantic_shared_renewal_batch.cpp"
struct CutPrepStats{
 U horizon=0,cuts=0,potential_pairs=0,strict_positive=0,aligned=0,direct_blocks=0,reverse_blocks=0,
   direct_tests=0,direct_byte_upper=0,reverse_byte_tests=0,reverse_onsets=0,named_peak=0,named_retained=0;
 double seconds=0;
};
struct CutMass{R complete{},pending{},total{};};
struct CutScoreStats{
 U candidates=0,cuts=0,horizon=0,ports=0,old_complete=0,old_strict=0,semantic_complete=0,semantic_strict=0,
   inverse_steps=0,propagations=0,named_peak=0;
 double packet_seconds=0,score_seconds=0,total_seconds=0;
};
static_assert(sizeof(CutPrepStats)==112 && sizeof(CutMass)==96 && sizeof(CutScoreStats)==112);
static constexpr UI CUT_NIL=UINT32_MAX;
struct StrictRec{UI i,r;U n;};
struct CutBlock{UI a,b;U q0,q1;};
struct CutHandle{
 const SIHandle&A;const CopyIndex&C;U H=0,K=0,M=0,cap;
 std::vector<UI>cuts,index;std::vector<U>aligned;std::vector<StrictRec>sparse;
 bool all=false,use_aligned=false;CutPrepStats st;Clock::time_point start;double sec;
 U payload()const{return checked(W(cuts.capacity()+index.capacity())*sizeof(UI)+W(aligned.capacity())*sizeof(U)+W(sparse.capacity())*sizeof(StrictRec));}
 void admit(W b){if(b>cap||b>SIZE_MAX)throw Halt("cut strict named payload");st.named_peak=std::max(st.named_peak,checked(b));}
 void inc(U&x,U y=1){x=checked(W(x)+y);}
 U qidx(U t)const{return t>H?UINT64_MAX:all?t:index[t]==CUT_NIL?UINT64_MAX:U(index[t]);}
 void store(U i,U r,W z,W scratch){
  if(!z)return;if(z>UINT64_MAX||z>intervals(i,K)||r>C.row(i)||qidx(i+r)==UINT64_MAX)throw Halt("strict donor count");
  inc(st.strict_positive);
  if(use_aligned)aligned[C.off[i]+r-1]=U(z);
  else{
   if(sparse.size()==sparse.capacity()){
    U need=sparse.size()+1,k=std::min<U>(st.potential_pairs,std::max<U>(need,sparse.capacity()?2*U(sparse.capacity()):1));
    W base=W(payload())-W(sparse.capacity())*sizeof(StrictRec)+scratch;
    if(base+W(k)*sizeof(StrictRec)>cap)k=need;
    admit(base+W(k)*sizeof(StrictRec));sparse.reserve(k);admit(W(payload())+scratch);
   }sparse.push_back({UI(i),UI(r),U(z)});
  }
 }
 CutHandle(const SIHandle&a,const UI*q,U nq,U memory,double seconds,int mode):
  A(a),C(*a.C),K(C.K),cap(memory),start(Clock::now()),sec(seconds){
  if(!q||!nq||nq>=CUT_NIL||mode<0||mode>2)throw Halt("requested cuts");
  for(U j=0;j<nq;j++)if(q[j]>A.raw.size()||(j&&q[j]<=q[j-1]))throw Halt("ordered unique cuts");
  H=q[nq-1];all=nq==H+1&&q[0]==0;st.horizon=H;st.cuts=nq;
  admit(W(nq+(all?0:H+1))*sizeof(UI));cuts.assign(q,q+nq);
  if(!all){index.assign(H+1,CUT_NIL);for(U j=0;j<nq;j++)index[q[j]]=UI(j);}
  if(!A.b||K<2||H<2){admit(payload());st.named_retained=payload();st.seconds=elapsed(start);return;}
  std::vector<CutBlock>B;
  for(U j=0;j<nq;j++){
   U t=cuts[j];if(t<2)continue;U a0=t> K-1?t-(K-1):1;a0=std::max<U>(1,a0);
   inc(st.potential_pairs,t-a0);
   if(B.empty()||a0>B.back().b)B.push_back({UI(a0),UI(t),j,j+1});
   else{B.back().b=UI(t);B.back().q1=j+1;}
  }
  W scratch=W(B.capacity())*sizeof(CutBlock)+W(K)*(sizeof(UI)+sizeof(U));
  M=C.off[H];W ab=W(M)*sizeof(U),sb=W(st.potential_pairs)*sizeof(StrictRec);
  use_aligned=ab<=sb&&W(payload())+scratch+ab<=cap;
  if(use_aligned){admit(W(payload())+scratch+ab);aligned.assign(M,0);st.aligned=1;}
  admit(W(payload())+scratch);std::vector<UI>L(K);std::vector<U>hist(K);
  const auto*p=reinterpret_cast<const uint8_t*>(A.raw.data());
  for(const auto&b:B){
   checktime(start,sec);W direct=0;
   // Actual M support and near window bound (memcmp maximum compared bytes).
   for(U q0=b.q0;q0<b.q1;q0++){
    checktime(start,sec);U t=cuts[q0];for(U r=1;r<K&&r<t;r++){
     U i=t-r;if(!C.get(i,r))continue;
     U d=std::min<U>(K-1,i);
     if(d>=r)direct+=W(d-r+1)*(r+1);direct+=1;
    }
   }
   // Per reverse onset: clear K histogram, one compare/update/increment
   // per near distance, one suffix accumulation per age, plus output.
   W rev=W(b.b-b.a)*(5*W(K)+1);
   bool reverse=mode==2||(mode==0&&rev<direct);
   if(!reverse){
    inc(st.direct_blocks);
    for(U q0=b.q0;q0<b.q1;q0++){
     U t=cuts[q0];for(U r=1;r<K&&r<t;r++){
      checktime(start,sec);U i=t-r,M0=C.get(i,r);if(!M0)continue;
      W z=W(K-r)*M0;
      for(U d=r;d<K&&d<=i;d++){
       inc(st.direct_tests);inc(st.direct_byte_upper,r);
       if(!std::memcmp(p+i,p+i-d,r)){U v=K-d;if(z<v)throw Halt("strict near count");z-=v;}
      }store(i,r,z,scratch);
     }
    }
   }else{
    inc(st.reverse_blocks);std::fill(L.begin(),L.end(),0);
    // Truncate LCP at block end. Every requested cut within this block
    // needs only prefix ages ending <= block end; indicator L>=r exact.
    for(U i=b.b;i>b.a;){
     --i;checktime(start,sec);inc(st.reverse_onsets);std::fill(hist.begin(),hist.end(),0);
     for(U d=1;d<K&&d<=i;d++){
      inc(st.reverse_byte_tests);L[d]=p[i]==p[i-d]?UI(std::min<U>(d,U(L[d])+1)):0;
      if(L[d])hist[L[d]]=checked(W(hist[L[d]])+K-d);
     }
     W corr=0;
     for(U r=K-1;r>0;--r){
      corr+=hist[r];if(i+r>b.b||qidx(i+r)==UINT64_MAX)continue;
      U M0=C.get(i,r);if(!M0){if(corr)throw Halt("near donor without complete");continue;}
      W z=W(K-r)*M0;if(z<corr)throw Halt("strict LCP correction");store(i,r,z-corr,scratch);
     }
    }
   }
  }
  if(!use_aligned){
   std::sort(sparse.begin(),sparse.end(),[](const StrictRec&a,const StrictRec&b){return a.i!=b.i?a.i<b.i:a.r<b.r;});
   for(U j=1;j<sparse.size();j++)if(sparse[j-1].i==sparse[j].i&&sparse[j-1].r==sparse[j].r)throw Halt("duplicate strict pair");
  }
  st.named_retained=payload();st.seconds=elapsed(start);
 }
 U strict(U i,U r,U &j)const{
  if(use_aligned)return r&&r<=C.row(i)?aligned[C.off[i]+r-1]:0;
  while(j<sparse.size()&&(sparse[j].i<i||(sparse[j].i==i&&sparse[j].r<r)))++j;
  if(j<sparse.size()&&sparse[j].i==i&&sparse[j].r==r)return sparse[j++].n;
  return 0;
 }
};
extern "C" void* sio_cut_prepare(void*h,const UI*cuts,U n,U memory,double seconds,int mode,CutPrepStats*out,int*rc)noexcept{
 try{if(!h||!out||!rc)return nullptr;*rc=2;auto z=std::make_unique<CutHandle>(*static_cast<SIHandle*>(h),cuts,n,memory,seconds,mode);*out=z->st;*rc=0;return z.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_cut_free(void*h)noexcept{delete static_cast<CutHandle*>(h);}
struct PTerm{UI age;R complete,strict;};
struct PLaunch{UI pos;std::vector<PTerm>T;};
struct PHead{
 std::vector<PLaunch>A;U terms=0;
 PHead(const std::string&z,const CutHandle&C){
  if(z.size()<28||z.compare(0,4,"NPL1"))throw Halt("prefix table magic");size_t p=4;
  U n=le(z,p,8),a=le(z,p,8),q=le(z,p,8);
  if(n<C.H||n>C.A.raw.size()||a>n||q>(z.size()-p)/4)throw Halt("prefix table frame");
  if(q){
   std::vector<UI>Q;Q.reserve(q);for(U j=0;j<q;j++){U t=le(z,p,4);if(t>n||j&&t<=Q.back())throw Halt("prefix table cut order");Q.push_back(UI(t));}
   for(UI t:C.cuts)if(t&&!std::binary_search(Q.begin(),Q.end(),t))throw Halt("strict prefix cut not covered");
  }
  U prev=0;bool first=true;
  for(U j=0;j<a;j++){
   U i=le(z,p,8),k=le(z,p,4);
   if(i>=n||!first&&i<=prev||k>(z.size()-p)/68)throw Halt("prefix onset");first=false;prev=i;
   PLaunch L{UI(i),{}};U last=0;
   for(U u=0;u<k;u++){
    U r=le(z,p,4);if(!r||r<=last||r>n-i)throw Halt("prefix age");last=r;
    auto readR=[&](){S x{le(z,p,8),signed_le(le(z,p,8))},y{le(z,p,8),signed_le(le(z,p,8))};return pm({x,y});};
    R x=readR(),s=readR();if(scmp(ap(x,s).lo,integer(1))>0)throw Halt("prefix mass >1");
    if(i<C.H&&r<=C.H-i){L.T.push_back({UI(r),x,s});++terms;}
   }if(i<C.H)A.push_back(std::move(L));
  }if(p!=z.size())throw Halt("prefix table trailing");
 }
};
struct PCandidate{U head,ga,gb;R old,sem;};
struct PPacket{
 std::vector<PHead>H;std::vector<PCandidate>C;std::vector<std::vector<U>>lanes;U terms=0,actives=0;
 PPacket(const std::string&z,const CutHandle&Q,U expected){
  if(z.size()<20||z.compare(0,4,"PCB1"))throw Halt("cut batch magic");size_t p=4;
  U h=le(z,p,8),n=le(z,p,8);if(!h||!n||n!=expected||h>n||h>(z.size()-p)/8)throw Halt("cut batch count");
  for(U j=0;j<h;j++){U k=le(z,p,8);if(k>z.size()-p)throw Halt("cut head frame");H.emplace_back(z.substr(p,k),Q);p+=k;terms=checked(W(terms)+H.back().terms);actives=checked(W(actives)+H.back().A.size());}
  lanes.resize(h);if(n>(z.size()-p)/20)throw Halt("cut candidate frame");
  for(U j=0;j<n;j++){
   U k=le(z,p,4),a=le(z,p,8),b=le(z,p,8);if(k>=h||(!a&&!b)||W(a)+b>UINT64_MAX)throw Halt("cut semantic gate");
   U G=a+b;C.push_back({k,a,b,rt(one(),a,G),rt(one(),b,G)});lanes[k].push_back(j);
  }if(p!=z.size())throw Halt("cut batch trailing");
 }
};
struct EventAt{UI pos;U h,j;};
struct CutEngine{
 const CutHandle&C;const SIHandle&A;const PPacket&Q;const U H,B,P,NQ;
 Clock::time_point start;double sec;CutScoreStats st;
 std::vector<UI>ports;std::vector<EventAt>act;
 std::vector<R>F,arrivals,oldz,semz;
 CutMass*out;R*baseout;
 R lit,copy,prefix=one();
 U ar=0,av=0,strict_ptr=0;
 struct NT{U h;const PTerm*e;};
 CutEngine(const CutHandle&c,const PPacket&q,CutMass*o,R*b,U memory,double seconds,Clock::time_point t):
  C(c),A(c.A),Q(q),H(c.H),B(q.C.size()),P(std::max<U>(1,c.K)+1),NQ(c.cuts.size()),start(t),sec(seconds),out(o),baseout(b){
  if(!A.a||W(A.a)+A.b>UINT64_MAX)throw Halt("old gate");
  lit=rt(one(),A.a,A.a+A.b);copy=rt(one(),A.b,A.a+A.b);
  for(U h=0;h<Q.H.size();h++){
   bool use=false;for(U k:Q.lanes[h])if(Q.C[k].gb){use=true;break;}if(!use)continue;
   for(U j=0;j<Q.H[h].A.size();j++){
    const auto&r=Q.H[h].A[j];act.push_back({r.pos,h,j});
    for(const auto&e:r.T)if(e.complete.hi.m)ports.push_back(UI(U(r.pos)+e.age));
   }
  }
  std::sort(act.begin(),act.end(),[](const EventAt&a,const EventAt&b){return a.pos<b.pos;});
  std::sort(ports.begin(),ports.end());ports.erase(std::unique(ports.begin(),ports.end()),ports.end());
  W named=C.payload()+W(sizeof(R))*(W(P)*B+W(ports.size())*B+2*W(B)+NQ)
    +W(NQ)*B*sizeof(CutMass)+W(ports.capacity())*sizeof(UI)+W(act.capacity())*sizeof(EventAt)
    +W(Q.actives)*sizeof(PLaunch)+W(Q.terms)*(sizeof(PTerm)+sizeof(NT))
    +W(Q.H.size())*(sizeof(PHead)+sizeof(std::vector<U>))+W(B)*(sizeof(PCandidate)+sizeof(U));
  if(named>memory||named>SIZE_MAX)throw Halt("cut score named payload");st.named_peak=checked(named);
  F.resize(size_t(W(P)*B));arrivals.resize(size_t(W(ports.size())*B));oldz.resize(B);semz.resize(B);
  for(U k=0;k<B;k++)F[k]=one();std::fill(out,out+size_t(W(NQ)*B),CutMass{});
  st.candidates=B;st.cuts=NQ;st.horizon=H;st.ports=ports.size();
 }
 void inc(U&x,U n=1){x=checked(W(x)+n);}
 U port(U t)const{auto p=std::lower_bound(ports.begin(),ports.end(),UI(t));if(p==ports.end()||*p!=t)throw Halt("native cut destination");return U(p-ports.begin());}
 void push(R*dst,const R*mass,R w){
  if(!w.hi.m)return;
  U z=0;for(U k=0;k<B;k++)if(mass[k].hi.m){dst[k]=ap(dst[k],mp(mass[k],w));++z;}inc(st.propagations,z);
 }
 void pending(U q,const R*mass,R w){
  if(q==UINT64_MAX||!w.hi.m)return;U z=0;
  for(U k=0;k<B;k++)if(mass[k].hi.m){auto&v=out[size_t(q*B+k)].pending;v=ap(v,mp(mass[k],w));++z;}inc(st.propagations,z);
 }
 void add_arrival(U i,R*cur){
  if(ar<ports.size()&&ports[ar]==i){R*z=&arrivals[size_t(ar*B)];for(U k=0;k<B;k++)cur[k]=ap(cur[k],z[k]);++ar;}
 }
 void finish_cut(U i,R*cur){
  U q=C.qidx(i);if(q==UINT64_MAX)return;
  baseout[q]=prefix;
  for(U k=0;k<B;k++){auto&z=out[size_t(q*B+k)];z.complete=cur[k];z.total=ap(z.complete,z.pending);}
 }
 void run(){
  auto now=Clock::now();
  for(U i=0;i<H;i++){
   checktime(start,sec);R*cur=&F[size_t((i%P)*B)];add_arrival(i,cur);finish_cut(i,cur);
   for(U k=0;k<B;k++){oldz[k]=cur[k];semz[k]={};cur[k]={};}
   std::vector<NT>T;U sm=0;
   while(av<act.size()&&act[av].pos==i){
    const auto&z=act[av++];const auto&launch=Q.H[z.h].A[z.j];
    for(U k:Q.lanes[z.h])if(Q.C[k].gb){R v=oldz[k];oldz[k]=mp(v,Q.C[k].old);semz[k]=mp(v,Q.C[k].sem);}
    for(const auto&e:launch.T){T.push_back({z.h,&e});sm=std::max<U>(sm,e.age);}
   }
   std::sort(T.begin(),T.end(),[](const NT&a,const NT&b){return a.e->age<b.e->age;});
   U len=A.b?std::min<U>(C.C.row(i),H-i):0,mx=std::max(len,sm),h=0;R v=one(),first=i?lit:one();U d0=i?intervals(i,C.K):0;
   if(!len){push(&F[size_t(((i+1)%P)*B)],oldz.data(),first);inc(st.old_complete);}
   for(U r=1;r<=mx;r++){
    v=mp(v,A.inv[i+r-1]);inc(st.inverse_steps);
    if(r<=len){
     R w=mp(rt(copy,C.C.get(i,r),d0),v);if(r==1)w=ap(w,first);
     push(&F[size_t(((i+r)%P)*B)],oldz.data(),w);inc(st.old_complete);
     U z=C.strict(i,r,strict_ptr);
     if(z){pending(C.qidx(i+r),oldz.data(),mp(rt(copy,z,d0),v));inc(st.old_strict);}
    }
    while(h<T.size()&&T[h].e->age==r){
     auto&t=T[h++];auto&e=*t.e;U end=i+r,q=C.qidx(end);
     R cw=mp(e.complete,v),sw=mp(e.strict,v);
     R*dst=cw.hi.m?&arrivals[size_t(port(end)*B)]:nullptr;
     if(cw.hi.m)inc(st.semantic_complete);if(sw.hi.m&&q!=UINT64_MAX)inc(st.semantic_strict);
     for(U k:Q.lanes[t.h])if(semz[k].hi.m){
      if(dst){dst[k]=ap(dst[k],mp(semz[k],cw));inc(st.propagations);}
      if(q!=UINT64_MAX&&sw.hi.m){auto&z=out[size_t(q*B+k)].pending;z=ap(z,mp(semz[k],sw));inc(st.propagations);}
     }
    }
   }
   if(h!=T.size())throw Halt("prefix term traversal");
   prefix=mp(prefix,A.inv[i]);
  }
  R*cur=&F[size_t((H%P)*B)];add_arrival(H,cur);finish_cut(H,cur);
  if(ar!=ports.size()||av!=act.size()||(!C.use_aligned&&strict_ptr!=C.sparse.size()))throw Halt("prefix port coverage");
  st.score_seconds=elapsed(now);st.total_seconds=elapsed(start);
 }
};
extern "C" int sio_cut_batch(void*h,const void*packet,U n,U candidates,U memory,double seconds,CutMass*out,U count,R*base,U qn,CutScoreStats*stats)noexcept{
 try{
  if(!h||!packet||!candidates||!out||!base||!stats)return 2;auto t=Clock::now();auto&C=*static_cast<CutHandle*>(h);
  if(qn!=C.cuts.size()||W(qn)*candidates!=count)return 2;
  PPacket Q(std::string(static_cast<const char*>(packet),size_t(n)),C,candidates);
  CutEngine E(C,Q,out,base,memory,seconds,t);E.st.packet_seconds=elapsed(t);E.run();*stats=E.st;return 0;
 }catch(...){return 2;}
}
