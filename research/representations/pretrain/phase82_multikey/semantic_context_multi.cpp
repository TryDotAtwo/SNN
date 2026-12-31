// Additive positive multi-channel donor kernel. Existing dual context
// indices are exact sufficient moments; no model/data fitting here.
#include "semantic_context_copy_dual.cpp"
struct CWInt{
 U x=0,y=0,z=0; // exact little-endian 192-bit sum
 explicit CWInt(U a=0):x(a){}
 void addmul(U a,U b){
  W p=W(a)*b,l=W(x)+U(p);x=U(l);
  W h=W(y)+U(p>>64)+U(l>>64);y=U(h);
  U c=U(h>>64);if(c>UINT64_MAX-z)throw Halt("192-bit ticket sum");z+=c;
 }
 bool zero()const{return !(x||y||z);}
 W low()const{return W(y)<<64|x;}
 bool less(const CWInt&o)const{return z!=o.z?z<o.z:y!=o.y?y<o.y:x<o.x;}
 S endpoint(bool up)const{
  if(!z)return ss(norm(low(),0,up));
  unsigned s=64-__builtin_clzll(z);U top;bool rest;
  if(s==64){top=z;rest=x||y;}
  else {top=(z<<(64-s))|(y>>s);rest=x||(y&((U(1)<<s)-1));}
  I e=64+s;
  if(up&&rest){if(top==UINT64_MAX)return ss({U(1)<<63,e+1});++top;}
  return ss({top,e});
 }
 R interval()const{return rr({endpoint(false),endpoint(true)});}
};
// Each term is one U64 ticket times one U64 count, at most U64
// channels plus base, so exact sum fits 192 bits under the finite ABI.
static R cwmratio(const CWInt&a,const CWInt&b,U&wide){
 if(b.zero()||b.less(a))throw Halt("multi donor probability");
 if(a.zero())return {};
 if(!b.z)return cwratio(a.low(),b.low(),wide);
 cwinc(wide);return pm(divideR(a.interval(),b.interval()));
}
static S cwmdiv(S a,const CWInt&b,U&wide){
 if(b.zero())throw Halt("multi upper denominator");
 if(!b.y&&!b.z)return ru(a,1,b.x);
 cwinc(wide);return ds(a,b.endpoint(false),true);
}
static unsigned cwbits(W n){
 U h=U(n>>64);return h?128-__builtin_clzll(h):n?64-__builtin_clzll(U(n)):0;
}
static int cwscaled(W a,I e,W b,I f){
 if(!a||!b)return a?1:b?-1:0;
 unsigned x=cwbits(a),y=cwbits(b);__int128 A=__int128(e)+x,B=__int128(f)+y;
 if(A!=B)return A>B?1:-1;
 if(x<y)a<<=y-x;else if(y<x)b<<=x-y;
 return a>b?1:a<b?-1:0;
}
struct CWMOffer{U a,b;I fee;};
struct CWMBound{U lo,hi,infinite;};
struct CWMulti{
 const CWIndex&X;const SIHandle&A;const CopyIndex&C;U N,K,R;
 std::vector<const CWIndex*> IX;
 std::vector<U>active,cursor,count;
 static const CWIndex&first(const void*const*p,U n){
  if(!p||!n||!p[0])throw Halt("multi index ABI");return *static_cast<const CWIndex*>(p[0]);
 }
 CWMulti(const void*const*p,U n):X(first(p,n)),A(X.A),C(X.C),N(X.N),K(X.K),R(n){
  IX.reserve(n);active.reserve(n);cursor.resize(n);count.resize(n);
  for(U r=0;r<n;r++){
   if(!p[r])throw Halt("multi null index");auto&x=*static_cast<const CWIndex*>(p[r]);
   if(&x.R!=&X.R||x.N!=N||x.K!=K)throw Halt("one immutable rank/source bank");IX.push_back(&x);
  }
 }
 static W named(U n){return W(n)*(sizeof(void*)+3*sizeof(U));}
 void select(U i){
  active.clear();
  for(U r=0;r<R;r++)if(IX[r]->D[i]){active.push_back(r);cursor[r]=IX[r]->off[i];}
 }
 template<class F>void row(U i,F f){
  U n=C.row(i),a=0,r0=1;
  for(U l=1;l<=n;){
   if(l>=r0){a=C.get(i,l);r0=l+1;if(!a)throw Halt("uniform COPY support");while(r0<=n&&C.get(i,r0)==a)++r0;}
   U end=r0;
   for(U r:active){
    auto&V=*IX[r];U k=cursor[r],last=V.off[i+1];while(k<last&&V.runs[k].end<l)++k;cursor[r]=k;
    count[r]=k<last?V.runs[k].count:0;
    if(k<last)end=std::min<U>(end,U(V.runs[k].end)+1);
   }
   f(l,end-l,a);l=end;
  }
 }
 void strict(U i){for(U r:active)count[r]=IX[r]->tail(i);}
 CWInt denominator(U i,const U*u)const{
  CWInt z(intervals(i,K));for(U r:active)if(u[r])z.addmul(IX[r]->D[i],u[r]);return z;
 }
 CWInt numerator(U m0,const U*u)const{
  CWInt z(m0);for(U r:active)if(u[r]&&count[r])z.addmul(count[r],u[r]);return z;
 }
};
static CWBatchStats cwm_score(const void*const*indices,U R,const U*tickets,const CWMOffer*offer,U B,U memory,double sec,Clock::time_point t,SIOScore*out){
 if(!R||!B||!tickets||!offer||!out)throw Halt("multi score menu");
 const auto&X=CWMulti::first(indices,R);U N=X.N,K=X.K,P=std::max<U>(1,K)+1;
 W named=cwadd(CWMulti::named(R),cwmul(sizeof(U),cwmul(R,B))); // actual ticket packet too
 named=cwadd(named,cwmul(sizeof(::R),cwadd(cwmul(P,B),W(6)*B)));
 named=cwadd(named,cwmul(B,sizeof(CWMOffer)+sizeof(CWInt)));
 if(named>memory||named>SIZE_MAX)throw Halt("multi score named payload");
 CWMulti M(indices,R);const auto&A=M.A;
 std::vector<::R>F(size_t(W(P)*B)),tail(B),mass(B),work(B),lit(B),copy(B);std::vector<CWInt>den(B);
 for(U k=0;k<B;k++){auto q=offer[k];if(!q.a||W(q.a)+q.b>UINT64_MAX)throw Halt("multi old gate");
  U T=q.a+q.b;lit[k]=rt(one(),q.a,T);copy[k]=rt(one(),q.b,T);F[k]=one();}
 CWBatchStats st;st.candidates=B;st.named=checked(named);U terms=0;
 for(auto*p:M.IX)cwinc(st.context_runs,p->runs.size());
 auto add=[&](::R*dst,const ::R*src){for(U k=0;k<B;k++)if(src[k].hi.m){dst[k]=ap(dst[k],src[k]);cwinc(st.propagations);}};
 for(U i=0;i<N;i++){
  checktime(t,sec);M.select(i);::R*cur=&F[size_t((i%P)*B)];::R byte=pm(divideR(one(),A.inv[i]));
  for(U k=0;k<B;k++){
   mass[k]=cur[k];cur[k]={};den[k]=M.denominator(i,tickets+k*R);
   work[k]=mp(mass[k],i?mp(byte,lit[k]):byte);cwinc(st.products);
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
static CWUpper cwm_upper(const void*const*indices,U R,const CWMBound*box,U ga,U gb,I fee,U memory,double sec,Clock::time_point t){
 if(!R||!box||!ga||W(ga)+gb>UINT64_MAX)throw Halt("multi box/gate");
 const auto&X=CWMulti::first(indices,R);U N=X.N,K=X.K,P=std::max<U>(1,K)+1;
 W named=cwadd(CWMulti::named(R),W(R)*(sizeof(S)+sizeof(U)+sizeof(CWMBound)));
 named=cwadd(named,W(P)*sizeof(S));if(named>memory||named>SIZE_MAX)throw Halt("multi upper named");
 CWMulti M(indices,R);const auto&A=M.A;
 for(U r=0;r<R;r++)if(box[r].infinite>1||!box[r].infinite&&box[r].hi<box[r].lo)throw Halt("multi box bound");
 std::vector<S>F(P),ar(R);std::vector<U>order;order.reserve(R);F[N%P]=integer(1);
 U T=ga+gb;S lit=rt(one(),ga,T).hi,copy=rt(one(),gb,T).hi;
 CWUpper st;st.named=checked(named);
 for(U i=N;i>0;){
  --i;checktime(t,sec);S byte=pm(divideR(one(),A.inv[i])).hi;
  S z=mu(F[(i+1)%P],i?mu(byte,lit):byte);
  if(i&&gb){
   M.select(i);S a0{};for(U r:M.active)ar[r]={};
   M.row(i,[&](U l,U len,U m0){
    S q{};for(U j=l;j<l+len;j++){q=au(q,F[(i+j)%P]);if((j&4095)==0)checktime(t,sec);}
    a0=au(a0,ru(q,m0,1));for(U r:M.active)if(M.count[r])ar[r]=au(ar[r],ru(q,M.count[r],1));
    cwinc(st.pair_runs);cwinc(st.terms,len);
   });
   if(M.C.censor[i]){a0=au(a0,integer(M.C.censor[i]));M.strict(i);for(U r:M.active)ar[r]=au(ar[r],integer(M.count[r]));cwinc(st.terms);}
   // Fixed lower tickets, then descending ratio prefix increments.
   // This is the exact vertex structure for a positive linear-fractional
   // box objective. Directed upward sums enclose every such prefix.
   CWInt den(intervals(i,K));S num=a0;order.clear();
   for(U r:M.active){
    U d=M.IX[r]->D[i];auto b=box[r];
    if(b.lo){den.addmul(d,b.lo);num=au(num,ru(ar[r],b.lo,1));}
    if(!b.infinite&&b.hi>b.lo)order.push_back(r);
   }
   std::sort(order.begin(),order.end(),[&](U r,U s){
    S a=ar[r],b=ar[s];U d=M.IX[r]->D[i],e=M.IX[s]->D[i];int c=cwscaled(W(a.m)*e,a.e,W(b.m)*d,b.e);
    return c?c>0:r<s;
   });
   S best=cwmdiv(num,den,st.wide_ratios);
   for(U r:order){
    U delta=box[r].hi-box[r].lo;den.addmul(M.IX[r]->D[i],delta);num=au(num,ru(ar[r],delta,1));
    S q=cwmdiv(num,den,st.wide_ratios);if(scmp(q,best)>0)best=q;
   }
   // Unbounded positive increments approach their own row ratio; any
   // finite mixture with them is bounded by the maximum of these limits
   // and the best finite-prefix average.
   for(U r:M.active)if(box[r].infinite){
    S q=ru(ar[r],1,M.IX[r]->D[i]);if(scmp(q,best)>0)best=q;
   }
   z=au(z,mu(copy,best));
  }
  F[i%P]=z;
 }
 st.raw_upper=mu(F[0],A.plan.base_inverse.hi);st.relative_paid_upper=feeS(ds(st.raw_upper,A.baseline.raw.lo,true),fee);
 st.seconds=elapsed(t);return st;
}
extern "C" int sio_context_multi_score(const void*const*indices,U n,const U*tickets,const CWMOffer*offer,U B,U memory,double seconds,SIOScore*out,CWBatchStats*stats)noexcept{
 try{if(!stats)return 1;auto t=Clock::now();*stats=cwm_score(indices,n,tickets,offer,B,memory,seconds,t,out);return 0;}catch(...){return 2;}
}
extern "C" int sio_context_multi_upper(const void*const*indices,U n,const CWMBound*box,U a,U b,I fee,U memory,double seconds,CWUpper*out)noexcept{
 try{if(!out)return 1;auto t=Clock::now();*out=cwm_upper(indices,n,box,a,b,fee,memory,seconds,t);return 0;}catch(...){return 2;}
}
extern "C" int sio_context_wide_sum(const U*a,const U*b,U n,S*out)noexcept{
 try{if(!a||!b||!out)return 1;CWInt z;for(U j=0;j<n;j++)z.addmul(a[j],b[j]);out[0]=z.endpoint(false);out[1]=z.endpoint(true);return 0;}catch(...){return 2;}
}
