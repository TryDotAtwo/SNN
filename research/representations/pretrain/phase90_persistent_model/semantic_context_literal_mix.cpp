#include "semantic_context_posterior.cpp"
struct CWLOffer{U a,b,la,lb;I fee;};
static CWBatchStats cwl_score(const void*const*indices,U R,const U*tickets,const CWLOffer*offer,const U*an,const U*ad,U B,U memory,double sec,Clock::time_point t,SIOScore*out){
 if(!R||!B||!tickets||!offer||!an||!ad||!out)throw Halt("multi score menu");
 const auto&X=CWMulti::first(indices,R);U N=X.N,K=X.K,P=std::max<U>(1,K)+1;
 W named=cwadd(CWMulti::named(R),cwmul(sizeof(U),cwmul(R,B))); // actual ticket packet too
 named=cwadd(named,cwmul(sizeof(::R),cwadd(cwmul(P,B),W(6)*B)));
 named=cwadd(named,cwmul(B,sizeof(CWLOffer)+sizeof(CWInt)));
 named=cwadd(named,W(2)*N*sizeof(U));
 if(named>memory||named>SIZE_MAX)throw Halt("multi score named payload");
 CWMulti M(indices,R);const auto&A=M.A;
 std::vector<::R>F(size_t(W(P)*B)),tail(B),mass(B),work(B),lit(B),copy(B);std::vector<CWInt>den(B);
 for(U k=0;k<B;k++){auto q=offer[k];if(!q.a||W(q.a)+q.b>UINT64_MAX||!q.la&&!q.lb||W(q.la)+q.lb>UINT64_MAX)throw Halt("multi old gate");
  U T=q.a+q.b;lit[k]=rt(one(),q.a,T);copy[k]=rt(one(),q.b,T);F[k]=one();}
 CWBatchStats st;st.candidates=B;st.named=checked(named);U terms=0;
 for(auto*p:M.IX)cwinc(st.context_runs,p->runs.size());
 auto add=[&](::R*dst,const ::R*src){for(U k=0;k<B;k++)if(src[k].hi.m){dst[k]=ap(dst[k],src[k]);cwinc(st.propagations);}};
 for(U i=0;i<N;i++){
  checktime(t,sec);M.select(i);::R*cur=&F[size_t((i%P)*B)];::R byte=pm(divideR(one(),A.inv[i]));if(!an[i]||an[i]>ad[i])throw Halt("literal distribution");::R alt=rt(one(),an[i],ad[i]);
  for(U k=0;k<B;k++){
   mass[k]=cur[k];cur[k]={};den[k]=M.denominator(i,tickets+k*R);
   auto q=offer[k];U lt=q.la+q.lb;::R mix=ap(rt(byte,q.la,lt),rt(alt,q.lb,lt));
   work[k]=mp(mass[k],i?mp(mix,lit[k]):mix);cwinc(st.products);
  }
  add(&F[size_t(((i+1)%P)*B)],work.data());
  auto weight=[&](U m0){
   for(U k=0;k<B;k++){
    if(!offer[k].b||!i||!mass[k].hi.m){work[k]={};continue;}
    auto n=M.numerator(m0,tickets+k*R);
    work[k]=mp(mass[k],mp(copy[k],cwmratio(n,den[k],st.wide_ratios)));cwinc(st.products);
   }
  };
  M.row(i,[&](U l,U len,U m0){
   weight(m0);cwinc(st.pair_runs);cwinc(st.uniform_records,len);cwinc(terms,len);
   for(U j=l;j<l+len;j++){add(&F[size_t(((i+j)%P)*B)],work.data());if((j&4095)==0)checktime(t,sec);}
  });
  if(M.C.censor[i]){M.strict(i);weight(M.C.censor[i]);add(tail.data(),work.data());cwinc(terms);}
  cwinc(st.positions);
 }
 for(U k=0;k<B;k++){
  ::R c=mp(F[size_t((N%P)*B+k)],A.plan.base_inverse),s=mp(tail[k],A.plan.base_inverse),r=ap(c,s),p=feeR(divideR(r,A.baseline.raw),offer[k].fee);
  out[k]={r,p,c,s,sign(p),0,offer[k].b?terms:0,checked(W(P)*sizeof(::R)),elapsed(t)};
 }st.seconds=elapsed(t);return st;
}

extern "C" int sio_context_literal_score(const void*const*indices,U n,const U*tickets,const CWLOffer*offer,const U*an,const U*ad,U B,U memory,double seconds,SIOScore*out,CWBatchStats*st)noexcept{
 try{if(!st)return 1;*st=cwl_score(indices,n,tickets,offer,an,ad,B,memory,seconds,Clock::now(),out);return 0;}catch(...){return 2;}
}
extern "C" int sio_context_ppm_probs(void*h,R*out,U n)noexcept{
 try{if(!h||!out)return 1;const auto&A=*static_cast<const SIHandle*>(h);if(n!=A.raw.size())return 1;
 for(U i=0;i<n;i++)out[i]=pm(divideR(one(),A.inv[i]));return 0;}catch(...){return 2;}
}
