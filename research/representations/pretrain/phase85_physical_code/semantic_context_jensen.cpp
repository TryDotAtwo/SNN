// Grouped expected-log (Jensen) gain from one frozen causal donor posterior.
// Candidate ticket vectors are whole-row laws, with caller profile partition.
// No source fitting or data access here.
#include "semantic_context_posterior.cpp"
using QI=__int128_t;
struct CWQWord{U lo;I hi;};
struct CWQBound{CWQWord lower,upper;U finite;};
struct CWQStats{U bytes=0,groups=0,offers=0,channels=0,runs=0,terms=0,row_lanes=0,products=0,logs=0,cache_hits=0,wide_ratios=0,named=0;double seconds=0;};
static QI cwqadd(QI a,QI b){QI z;if(__builtin_add_overflow(a,b,&z))throw Halt("Jensen tick sum");return z;}
static CWQWord cwqword(QI a){W z=W(a);return {U(z),I(z>>64)};}
static bool cwqeq(const CWInt&a,const CWInt&b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}
struct CWQPair{QI lo=0,hi=0;};
static CWQPair cwqsub(CWQPair a,CWQPair b){return {cwqadd(a.lo,-b.hi),cwqadd(a.hi,-b.lo)};}
static CWQPair cwqsum(CWQPair a,CWQPair b){return {cwqadd(a.lo,b.lo),cwqadd(a.hi,b.hi)};}
// Directed base-2 logarithm in ticks 2^-p. Squaring a normalized
// mantissa reveals the next binary digit of log2; outward rounding
// at each squaring preserves order, including carry-to-2 normalization.
struct CWQLog{
 struct Slot{U m=0,lo=0,hi=0;};
 unsigned p;std::vector<Slot>cache;CWQStats&st;
 CWQLog(unsigned p,U n,CWQStats&s):p(p),cache(n),st(s){if(!p||p>55)throw Halt("Jensen log tick width");}
 U fraction(U m,bool up){
  U bit0=U(1)<<63;if(m<bit0)throw Halt("Jensen normalized log");
  if(m==bit0)return 0;U q=0;
  for(unsigned k=0;k<p;k++){
   W z=W(m)*m;unsigned b=(z>>127)!=0,sh=63+b;W y=z>>sh;
   if(up&&(z&((W(1)<<sh)-1)))++y;
   if(y==(W(1)<<64)){if(b)throw Halt("Jensen log carry");b=1;y=bit0;}
   if(y<bit0||y>UINT64_MAX)throw Halt("Jensen log square");
   q=(q<<1)|b;m=U(y);
  }
  return q+U(up&&m!=bit0);
 }
 std::pair<U,U> parts(U m){
  cwinc(st.logs);
  Slot*s=cache.empty()?nullptr:&cache[size_t((m^(m>>32))*0x9e3779b97f4a7c15ULL)%cache.size()];
  if(s&&s->m==m){cwinc(st.cache_hits);return {s->lo,s->hi};}
  U lo=fraction(m,false),hi=fraction(m,true);
  if(s)*s={m,lo,hi};return {lo,hi};
 }
 CWQPair log(R x){
  if(!x.lo.m||!x.hi.m)throw Halt("Jensen positive log");
  auto a=parts(x.lo.m),b=x.hi.m==x.lo.m?a:parts(x.hi.m);
  QI q=QI(1)<<p;
  return {(QI(x.lo.e)+63)*q+a.first,(QI(x.hi.e)+63)*q+b.second};
 }
 CWQPair integer(const CWInt&x){if(x.zero())throw Halt("Jensen count log");return log(x.interval());}
 CWQPair diff(const CWInt&a,const CWInt&b){return cwqeq(a,b)?CWQPair{}:cwqsub(integer(a),integer(b));}
 CWQPair ratio(U a,U b,U c,U d){
  // log(a/b)-log(c/d); exact equality skip.
  if(!a||!b||!c||!d)throw Halt("Jensen gate log");
  if(W(a)*d==W(c)*b)return {};
  return cwqsum(diff(CWInt(a),CWInt(c)),diff(CWInt(d),CWInt(b)));
 }
};
// 0<=x<=1. Utility magnitudes are <= U64 after checked log range
// (integer count width<=192, gates<=64 bits, p<=55).
static QI cwqproduct(QI q,S x,bool up){
 if(!q||!x.m)return 0;
 bool neg=q<0;W m=neg?W(-(q+1))+1:W(q);
 if(m>UINT64_MAX||x.e>-63)throw Halt("Jensen product envelope");
 W z=W(x.m)*U(m);bool ceil=up!=neg;W t=0;QI sh=-QI(x.e);
 if(sh>=128)t=ceil&&z;
 else {unsigned s=unsigned(sh);t=z>>s;if(ceil&&(z&((W(1)<<s)-1)))++t;}
 return neg?-QI(t):QI(t);
}
static CWQPair cwqweighted(R rho,CWQPair v){
 rho=pm(rho);
 return {cwqproduct(v.lo,v.lo<0?rho.hi:rho.lo,false),
         cwqproduct(v.hi,v.hi<0?rho.lo:rho.hi,true)};
}
struct CWQAccum{CWQPair q{};bool finite=true;};
static CWQStats cwm_jensen(CWPosterior&P,const void*const*newindices,U nr,const U*tickets,
 const CWMOffer*offer,U B,const UI*profile,U n,U G,unsigned p,U cache,U memory,double sec,Clock::time_point t,CWQBound*out,CWQBound*totals){
 if(!newindices||!nr||!tickets||!offer||!B||!G||n!=P.N||n&&!profile||!out||!totals||!p||p>55)throw Halt("Jensen menu/profile ABI");
 U oldn=P.M.R;W maxr=cwadd(oldn,nr),ng=cwmul(B,G),maxnamed=0;
 // Include external packet/output, union preparation and score scratch.
 auto charge=[&](W q){maxnamed=cwadd(maxnamed,q);};
 charge(cwmul(n,sizeof(UI)));charge(cwmul(nr,sizeof(void*)));charge(cwmul(cwmul(nr,B),sizeof(U)));
 charge(cwmul(maxr,sizeof(void*)+sizeof(U)+sizeof(unsigned char)));
 charge(cwmul(nr,sizeof(U)));charge(CWMulti::named(checked(maxr)));
 charge(cwmul(cwmul(B,maxr),sizeof(U)));charge(cwmul(B,sizeof(CWMOffer)+2*sizeof(CWQPair)+2*sizeof(U)+sizeof(CWInt)*2+sizeof(unsigned char)*3));
 charge(cwmul(ng,sizeof(CWQAccum)+sizeof(CWQBound)));charge(cwmul(B,sizeof(CWQBound)));charge(cwmul(cache,sizeof(CWQLog::Slot)));
 if(maxnamed>memory||maxnamed>SIZE_MAX)throw Halt("Jensen named payload");
 // Preserve every duplicate occurrence, match identical index pointers
 // between old and candidate packet whenever possible.
 std::vector<const void*>ptr;ptr.reserve(checked(maxr));
 std::vector<U>old;old.reserve(checked(maxr));
 for(U r=0;r<oldn;r++){ptr.push_back(P.M.IX[r]);old.push_back(P.u[r]);}
 std::vector<unsigned char>used(size_t(maxr),0);std::vector<U>map(nr);
 for(U r=0;r<nr;r++){
  if(!newindices[r])throw Halt("Jensen new index");
  U j=0;while(j<ptr.size()&&(used[j]||ptr[j]!=newindices[r]))++j;
  if(j==ptr.size()){ptr.push_back(newindices[r]);old.push_back(0);}
  used[j]=1;map[r]=j;
 }
 U Rn=ptr.size();CWMulti M(ptr.data(),Rn);
 if(&M.X.R!=&P.M.X.R||M.N!=P.N||M.K!=P.K)throw Halt("Jensen immutable source");
 std::vector<U>v(size_t(W(B)*Rn),0);
 for(U k=0;k<B;k++)for(U r=0;r<nr;r++)v[k*Rn+map[r]]=tickets[k*nr+r];
 CWQStats st;st.bytes=n;st.groups=G;st.offers=B;st.channels=Rn;st.named=checked(maxnamed);
 CWQLog log(p,cache,st);std::vector<CWQPair>lit(B),copy(B);
 std::vector<unsigned char>diff_l(B),diff_c(B),change(B);
 std::vector<CWInt>den(B),num(B);
 std::vector<U>g(B);std::vector<CWQAccum>sum(static_cast<size_t>(ng));
 for(U k=0;k<B;k++){
  if(!offer[k].a||W(offer[k].a)+offer[k].b>UINT64_MAX)throw Halt("Jensen candidate gate");
  g[k]=offer[k].a+offer[k].b;diff_l[k]=W(offer[k].a)*P.G!=W(P.ga)*g[k];
  diff_c[k]=W(offer[k].b)*P.G!=W(P.gb)*g[k];lit[k]=log.ratio(offer[k].a,g[k],P.ga,P.G);
  if(P.gb&&offer[k].b)copy[k]=log.ratio(offer[k].b,g[k],P.gb,P.G);
 }
 auto add=[&](CWQAccum&A,::R rho,CWQPair x){
  if(!A.finite||!rho.hi.m||(!x.lo&&!x.hi))return;
  A.q=cwqsum(A.q,cwqweighted(rho,x));cwinc(st.products);
 };
 for(U i=0;i<n;i++){
  checktime(t,sec);U pg=profile[i];if(pg>=G)throw Halt("Jensen profile ID");
  if(!i)continue;auto*A=&sum[size_t(W(pg)*B)];::R ql{};bool got_l=false;
  for(U k=0;k<B;k++)if(A[k].finite&&diff_l[k]){
   if(!got_l){ql=P.literal_post(i);got_l=true;}add(A[k],ql,lit[k]);
  }
  if(!P.gb||!P.copy_suffix[i].hi.m)continue;
  M.select(i);auto d0=M.denominator(i,old.data());::R qcopy=P.launch(i);
  bool any=false;
  for(U k=0;k<B;k++){
   change[k]=0;if(!A[k].finite)continue;
   if(!offer[k].b){A[k].finite=false;continue;}
   auto*t=v.data()+k*Rn;bool changed=diff_c[k];
   for(U r:M.active)if(t[r]!=old[r]){changed=true;break;}
   if(!changed)continue;change[k]=1;any=true;cwinc(st.row_lanes);
   den[k]=M.denominator(i,t);add(A[k],qcopy,cwqsum(copy[k],log.diff(d0,den[k])));
  }
  if(!any)continue;
  auto row=[&](U l,U count,U m0,bool strict){
   auto o=M.numerator(m0,old.data());bool changed=false;
   for(U k=0;k<B;k++)if(change[k]){num[k]=M.numerator(m0,v.data()+k*Rn);if(!cwqeq(num[k],o))changed=true;}
   if(!changed)return;
   ::R beta{};
   if(strict)beta=one();else for(U j=l;j<l+count;j++){
    beta=ap(beta,P.beta[i+j]);if((j&4095)==0)checktime(t,sec);
   }
   ::R post=P.responsibility(mp(mp(mp(P.alpha[i],P.copy),cwmratio(o,d0,st.wide_ratios)),beta));
   for(U k=0;k<B;k++)if(change[k]&&!cwqeq(num[k],o))add(A[k],post,log.diff(num[k],o));
   cwinc(st.runs);cwinc(st.terms,count);
  };
  M.row(i,[&](U l,U count,U m0){row(l,count,m0,false);});
  if(M.C.censor[i]){M.strict(i);row(0,1,M.C.censor[i],true);}
 }
 auto finish=[](CWQAccum z)->CWQBound{return {cwqword(z.q.lo),cwqword(z.q.hi),U(z.finite)};};
 for(U k=0;k<B;k++){
  CWQAccum total;
  for(U j=0;j<G;j++){
   auto z=sum[j*B+k];out[j*B+k]=finish(z);
   if(!z.finite)total.finite=false;
   if(total.finite)total.q=cwqsum(total.q,z.q);
  }
  totals[k]=finish(total);
 }
 st.seconds=elapsed(t);return st;
}
extern "C" int sio_context_jensen(void*h,const void*const*indices,U nr,const U*tickets,
 const CWMOffer*offer,U B,const UI*profile,U n,U G,unsigned p,U cache,U memory,double seconds,CWQBound*out,CWQBound*totals,CWQStats*stats)noexcept{
 try{if(!h||!stats)return 1;auto t=Clock::now();*stats=cwm_jensen(*static_cast<CWPosterior*>(h),indices,nr,tickets,offer,B,profile,n,G,p,cache,memory,seconds,t,out,totals);return 0;}
 catch(...){return 2;}
}
// Independent scalar directed-log controls, including extreme normalized
// mantissas/integers. Inputs proper positive R32.
extern "C" int sio_context_jensen_log(const R*x,U n,unsigned p,CWQBound*out)noexcept{
 try{if(!x||!out)return 1;CWQStats st;CWQLog l(p,0,st);for(U j=0;j<n;j++){auto z=l.log(x[j]);out[j]={cwqword(z.lo),cwqword(z.hi),1};}return 0;}catch(...){return 2;}
}
