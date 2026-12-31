// Frozen multi-context renewal posterior and packed all-use donor moments.
// One forward/backward; no candidate generation or corpus access.
#include "semantic_context_multi.cpp"
struct CWPostStats{
 R absolute{},raw{},relative_original{},complete{},censor{};
 U bytes=0,records=0,channels=0,old_runs=0,terms=0,wide_ratios=0,named=0;
 double backward_seconds=0,forward_seconds=0,total_seconds=0;
};
struct CWExportStats{U bytes=0,records=0,named=0,counts=0,arc_posterior=0;double seconds=0;};
struct CWPosterior{
 CWMulti M;const SIHandle&A;U N,K,ga,gb,G;std::vector<U>u;
 std::vector<R>alpha,beta,copy_suffix;R Z{},tail{},lit,copy;
 CWPostStats st;
 static W need(U n,U N){return cwadd(CWMulti::named(n)+W(n)*sizeof(U),W(3)*(N+1)*sizeof(R));}
 CWPosterior(const void*const*indices,U n,const U*tickets,U a,U b,U memory,double sec,Clock::time_point t):
 M(indices,n),A(M.A),N(M.N),K(M.K),ga(a),gb(b),G(checked(W(a)+b)),u(tickets,tickets+n){
  if(!ga||!tickets||need(n,N)>memory)throw Halt("posterior cap/gate");
  lit=rt(one(),ga,G);copy=rt(one(),gb,G);alpha.resize(N+1);beta.resize(N+1);copy_suffix.resize(N+1);
  beta[N]=one();st.bytes=N;st.records=M.C.nz;st.channels=n;st.named=checked(need(n,N));
  for(U i=N;i>0;){
   --i;checktime(t,sec);R z=mp(literal(i),beta[i+1]),c{};
   if(i&&gb){
    M.select(i);auto den=M.denominator(i,u.data());
    M.row(i,[&](U l,U len,U m0){
     auto num=M.numerator(m0,u.data());R w=mp(copy,cwmratio(num,den,st.wide_ratios)),v{};
     for(U j=l;j<l+len;j++){v=ap(v,beta[i+j]);if((j&4095)==0)checktime(t,sec);}
     c=ap(c,mp(w,v));cwinc(st.old_runs);cwinc(st.terms,len);
    });
    if(M.C.censor[i]){M.strict(i);c=ap(c,mp(copy,cwmratio(M.numerator(M.C.censor[i],u.data()),den,st.wide_ratios)));cwinc(st.terms);}
   }
   copy_suffix[i]=c;beta[i]=ap(z,c);
  }
  st.backward_seconds=elapsed(t);auto f=Clock::now();alpha[0]=one();
  for(U i=0;i<N;i++){
   checktime(t,sec);R q=alpha[i];alpha[i+1]=ap(alpha[i+1],mp(q,literal(i)));
   if(i&&gb){
    M.select(i);auto den=M.denominator(i,u.data());
    M.row(i,[&](U l,U len,U m0){
     R w=mp(q,mp(copy,cwmratio(M.numerator(m0,u.data()),den,st.wide_ratios)));
     for(U j=l;j<l+len;j++){alpha[i+j]=ap(alpha[i+j],w);if((j&4095)==0)checktime(t,sec);}
    });
    if(M.C.censor[i]){M.strict(i);tail=ap(tail,mp(q,mp(copy,cwmratio(M.numerator(M.C.censor[i],u.data()),den,st.wide_ratios))));}
   }
  }
  R z=ap(alpha[N],tail),y=beta[0];Z=rr({scmp(z.lo,y.lo)>=0?z.lo:y.lo,scmp(z.hi,y.hi)<=0?z.hi:y.hi});
  if(!Z.lo.m)throw Halt("posterior positive evidence");
  st.absolute=Z;st.raw=mp(Z,A.plan.base_inverse);st.relative_original=divideR(st.raw,A.baseline.raw);
  st.complete=mp(alpha[N],A.plan.base_inverse);st.censor=mp(tail,A.plan.base_inverse);
  st.forward_seconds=elapsed(f);st.total_seconds=elapsed(t);
 }
 R literal(U i)const{R p=pm(divideR(one(),A.inv[i]));return i?mp(p,lit):p;}
 R responsibility(R x)const{return pm(divideR(x,Z));}
 R launch(U i)const{return responsibility(mp(alpha[i],copy_suffix[i]));}
 R literal_post(U i)const{return responsibility(mp(mp(alpha[i],literal(i)),beta[i+1]));}
 R lambda(U i,const CWInt&den)const{
  if(!i||!gb)return {};return divideR(divideR(mp(alpha[i],copy),den.interval()),Z);
 }
 static void words(U*out,const CWInt&x){out[0]=x.x;out[1]=x.y;out[2]=x.z;}
 CWExportStats export_all(U*off,U offn,R*lc,U records,R*ls,R*ld,R*cl,R*lp,U n,
      U*dc,U*mc,U*sc,R*ac,R*as,U memory,double sec,Clock::time_point t){
  if(!off||offn!=N+1||records!=M.C.nz||records&&!lc||n!=N||N&&(!ls||!ld||!cl))throw Halt("posterior packed ABI");
  bool counts=dc||mc||sc,post=ac||as;
  if(counts&&(!dc||records&&!mc||!sc)||post&&(records&&!ac||!as))throw Halt("posterior optional packet ABI");
  W named=W(offn)*sizeof(U)+W(records)*sizeof(R)+W(N)*3*sizeof(R)
    +(lp?W(N)*sizeof(R):0)+(counts?W(3)*(W(2)*N+records)*sizeof(U):0)
    +(post?W(records+N)*sizeof(R):0);
  if(named>memory||named>SIZE_MAX)throw Halt("posterior output payload");
  std::copy(M.C.off.begin(),M.C.off.end(),off);
  for(U i=0;i<N;i++){
   checktime(t,sec);M.select(i);auto den=M.denominator(i,u.data());
   if(counts)words(dc+3*i,den);
   R w=lambda(i,den),q=launch(i);cl[i]=q;ld[i]=i&&gb?pm(divideR(q,den.interval())):R{};
   ls[i]=M.C.censor[i]?pm(w):R{};
   if(lp)lp[i]=literal_post(i);
   for(U l=1;l<=M.C.row(i);l++){lc[M.C.off[i]+l-1]=pm(mp(w,beta[i+l]));if((l&4095)==0)checktime(t,sec);}
   if(counts||post){
    M.row(i,[&](U l,U len,U m0){
     auto num=M.numerator(m0,u.data());R ni=num.interval();
     for(U j=l;j<l+len;j++){
      U k=M.C.off[i]+j-1;if(counts)words(mc+3*k,num);
      if(post)ac[k]=pm(mp(lc[k],ni));
      if((j&4095)==0)checktime(t,sec);
     }
    });
    CWInt z0;if(M.C.censor[i]){M.strict(i);z0=M.numerator(M.C.censor[i],u.data());}
    if(counts)words(sc+3*i,z0);if(post)as[i]=pm(mp(ls[i],z0.interval()));
   }
  }
  return {N,records,checked(named),U(counts),U(post),elapsed(t)};
 }
};
extern "C" void* sio_context_posterior_prepare(const void*const*indices,U n,const U*tickets,U a,U b,U memory,double seconds,CWPostStats*out,int*rc)noexcept{
 try{
  if(!out||!rc||!tickets)return nullptr;*rc=2;auto t=Clock::now();const auto&X=CWMulti::first(indices,n);
  if(CWPosterior::need(n,X.N)>memory||CWPosterior::need(n,X.N)>SIZE_MAX)throw Halt("posterior preflight");
  auto p=std::make_unique<CWPosterior>(indices,n,tickets,a,b,memory,seconds,t);*out=p->st;*rc=0;return p.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void sio_context_posterior_free(void*h)noexcept{delete static_cast<CWPosterior*>(h);}
extern "C" int sio_context_posterior_export(void*h,U*off,U offn,R*lc,U records,R*ls,R*ld,R*cl,R*lp,U n,
 U*dc,U*mc,U*sc,R*ac,R*as,U memory,double seconds,CWExportStats*out)noexcept{
 try{if(!h||!out)return 1;auto t=Clock::now();auto&p=*static_cast<CWPosterior*>(h);*out=p.export_all(off,offn,lc,records,ls,ld,cl,lp,n,dc,mc,sc,ac,as,memory,seconds,t);return 0;}
 catch(...){return 2;}
}
