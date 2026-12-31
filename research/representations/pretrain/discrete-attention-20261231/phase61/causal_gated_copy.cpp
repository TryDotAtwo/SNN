// CIG1 context gate chart. Reuse the independent audited CIC1 positive
// mantissa arithmetic and raw prefix match count compiler. No data IO.
#define main legacy_cic1_main
#include "causal_interval_copy.cpp"
#undef main
#include <cmath>
#include <new>
struct Gate { U a,b; };
struct CGResult {U lo_m;I lo_e;U hi_m;I hi_e;U named_bytes;U nnz;double seconds;};
struct CGPosterior {double logratio,total_base,total_copy;U finite;double seconds;};
static long double neginf(){return -std::numeric_limits<long double>::infinity();}
static long double ladd(long double a,long double b){if(a==neginf())return b;if(b==neginf())return a;if(a<b)std::swap(a,b);return a+std::log1pl(std::exp2l(b-a))/std::log(2.0L);}
static bool expired(Clock::time_point t,double sec){return sec>=0&&elapsed(t)>sec;}
static U den(Gate x){if(!x.a||x.a>std::numeric_limits<U>::max()-x.b)throw std::domain_error("gate U64 odds");return x.a+x.b;}
struct CG : Index {
 U n,K,C,nnz=0,named=0;std::vector<uint32_t> q;
 // All-copy matching lengths at a position form prefix 1..maxlen.
 // CSR optional only if smaller and transposition transient fits.
 std::vector<U> offsets;std::vector<uint32_t> values;std::vector<U> tails;
 std::vector<long double> pref;
 CG(const char *r,U N,const char *e,U E,U requested,U memory,double seconds):Index(std::string(r,N)),n(N),K(std::min(requested,N)){
  auto t=Clock::now();if(!n||!requested||E!=48+96*n||std::memcmp(e,"CTE1",4)||u64(e+4)!=8*n)throw std::domain_error("CTE1 raw shape");C=u32(e+12);if(!C)throw std::domain_error("CTE1 context count");
  W base_bytes=W(n)*(sizeof(R)+sizeof(uint32_t)+1)+W(n+1)*sizeof(long double)+W(K)*sizeof(U);
  W scratch=std::max(W(n+1)*sizeof(R),2*W(n+1)*sizeof(long double))+W(C)*(2*sizeof(Gate)+4*sizeof(long double));
  W match_bytes=W(n)*K*sizeof(uint32_t);if(base_bytes+scratch+match_bytes>memory)throw std::length_error("named index cap");
  q.resize(n);inv.resize(n);pref.resize(n+1);pref[0]=0;tails.resize(K);
  for(U i=0;i<n;i++){
   q[i]=u32(e+48+96*i);if(q[i]>=C)throw std::domain_error("phase0 context ID");R r0=one();long double z=0;
   for(int j=0;j<8;j++){const char*p=e+48+12*(8*i+j);U a=u32(p+4),d=u32(p+8);if(!a||a>=d||u32(p)>=C)throw std::domain_error("CTE1 proper row");U v=((uint8_t(raw[i])>>(7-j))&1)?a:d-a;r0=rat(r0,d,v);z+=std::log2l((long double)d/v);}
   inv[i]=r0;pref[i+1]=pref[i]+z;
  }
  for(U k=1;k<=K;k++){if(expired(t,seconds))throw std::runtime_error("deadline");nnz+=append_length();}
  W csr=W(n+1)*sizeof(U)+W(nnz)*sizeof(uint32_t);
  if(csr<match_bytes&&base_bytes+scratch+match_bytes+csr<=memory){
   offsets.resize(n+1);values.reserve(nnz);
   for(U i=0;i<n;i++){for(U j=0;j<K;j++){U c=M[j][i];if(!c)break;values.push_back(uint32_t(c));}offsets[i+1]=values.size();}
   if(values.size()!=nnz)throw std::logic_error("copy length closure");std::vector<std::vector<uint32_t>>().swap(M);match_bytes=csr;
  }
  // Censored source choices are exactly longer-than-observed lengths,
  // precompute once; never use beyond-prefix source bytes at generation.
  for(U rlen=1;rlen<K&&rlen<=n;rlen++){
   if(expired(t,seconds))throw std::runtime_error("deadline");U i=n-rlen;if(rlen>i)continue;W c=0;
   for(U p=0;p+rlen<i;p++)if(!std::memcmp(raw.data()+p,raw.data()+i,rlen))c+=std::min(K,i-p)-rlen;
   if(c>std::numeric_limits<U>::max())throw std::overflow_error("tail count");tails[rlen]=U(c);
  }
  named=U(base_bytes+scratch+match_bytes);
 }
 U hit(U i,U l)const{if(!offsets.empty())return l<=offsets[i+1]-offsets[i]?values[offsets[i]+l-1]:0;return M[l-1][i];}
 U censor(U i)const{U r=n-i;return r<K?tails[r]:0;}
 std::vector<Gate> rates(U a,U b,const uint32_t *keys,const U*aa,const U*bb,U m)const{
  Gate x{a,b};den(x);std::vector<Gate> G(C,x);U last=0;
  for(U j=0;j<m;j++){U i=keys[j];if(i>=C||(j&&i<=last))throw std::domain_error("gate context order");G[i]={aa[j],bb[j]};den(G[i]);last=i;}
  return G;
 }
 R score_box(const std::vector<Gate>&low,const std::vector<Gate>&high,double seconds)const{
  auto t=Clock::now();std::vector<R> F(n+1);F[0]=one();R tail{};
  for(U j=0;j<C;j++)if(W(low[j].b)*den(high[j])>W(high[j].b)*den(low[j]))throw std::domain_error("gate interval order");
  auto basefactor=[](R r,Gate L,Gate H){return R{ratio(r.lo,H.a,den(H),false),ratio(r.hi,L.a,den(L),true)};};
  auto copyfactor=[](R r,Gate L,Gate H){return R{ratio(r.lo,L.b,den(L),false),ratio(r.hi,H.b,den(H),true)};};
  for(U i=0;i<n;i++){
   if((i&4095)==0&&expired(t,seconds))throw std::runtime_error("deadline");
   if(!i){F[1]=plus(F[1],F[0]);continue;}
   Gate l=low[q[i]],h=high[q[i]];F[i+1]=plus(F[i+1],basefactor(F[i],l,h));if(!h.b)continue;
   U d=intervals(i,K);R f=copyfactor(F[i],l,h),v=one();U qmax=std::min(K,n-i);
   for(U len=1;len<=qmax;len++){U c=hit(i,len);if(!c)break;v=times(v,inv[i+len-1]);F[i+len]=plus(F[i+len],times(rat(f,c,d),v));}
   U c=censor(i);if(c){R z=one();for(U j=i;j<n;j++)z=times(z,inv[j]);tail=plus(tail,times(rat(f,c,d),z));}
  }
  return plus(F[n],tail);
 }
 void posterior(const std::vector<Gate>&G,double *output,CGPosterior*P,double seconds)const{
  auto t=Clock::now();std::vector<long double>A(n+1,neginf()),B(n+1,neginf());A[0]=0;A[1]=0;B[n]=0;long double tail=neginf();
  auto logs=[](Gate g){U d=den(g);return std::pair<long double,long double>{std::log2l((long double)g.a/d),g.b?std::log2l((long double)g.b/d):neginf()};};
  auto edge=[&](U i,U l,U c){return std::log2l((long double)c/intervals(i,K))+pref[i+l]-pref[i];};
  for(U i=1;i<n;i++){
   if((i&4095)==0&&expired(t,seconds))throw std::runtime_error("deadline");auto [a,b]=logs(G[q[i]]);A[i+1]=ladd(A[i+1],A[i]+a);if(b==neginf())continue;
   for(U l=1;l<=std::min(K,n-i);l++){U c=hit(i,l);if(!c)break;A[i+l]=ladd(A[i+l],A[i]+b+edge(i,l,c));}
   U c=censor(i);if(c)tail=ladd(tail,A[i]+b+edge(i,n-i,c));
  }
  long double Z=ladd(A[n],tail);std::vector<long double>pp(C,neginf()),mm(C,neginf()),bc(C),cc(C);
  for(U i=n;i-->1;){
   if((i&4095)==0&&expired(t,seconds))throw std::runtime_error("deadline");auto [a,b]=logs(G[q[i]]);long double cp=neginf();
   for(U l=1;l<=std::min(K,n-i);l++){U c=hit(i,l);if(!c)break;cp=ladd(cp,edge(i,l,c)+B[i+l]);}
   U c=censor(i);if(c)cp=ladd(cp,edge(i,n-i,c));B[i]=ladd(a+B[i+1],b+cp);
   // Unweighted outgoing edge derivatives even when current gate OFF.
   U k=q[i];long double x=A[i]+B[i+1]-Z,y=A[i]+cp-Z;mm[k]=ladd(mm[k],x);pp[k]=ladd(pp[k],y);
   bc[k]+=std::exp2l(x+a);if(b!=neginf()&&cp!=neginf())cc[k]+=std::exp2l(y+b);
  }
  B[0]=B[1];long double sb=0,sc=0;bool ok=std::isfinite(Z)&&std::isfinite(B[0]);
  for(U k=0;k<C;k++){output[4*k]=double(bc[k]);output[4*k+1]=double(cc[k]);output[4*k+2]=double(pp[k]);output[4*k+3]=double(mm[k]);sb+=bc[k];sc+=cc[k];ok&=std::isfinite(bc[k])&&std::isfinite(cc[k]);}
  *P={double(Z),double(sb),double(sc),U(ok),elapsed(t)};
 }
};
extern "C"{
 void* cg_create(const char*r,U N,const char*e,U E,U K,U memory,double seconds,int*status,CGResult*out){auto t=Clock::now();try{auto h=new CG(r,N,e,E,K,memory,seconds);*status=0;*out={0,0,0,0,h->named,h->nnz,elapsed(t)};return h;}catch(...){*status=1;return nullptr;}}
 void cg_free(void*h){delete (CG*)h;}
 int cg_score(void*h,U a,U b,const uint32_t*key,const U*aa,const U*bb,U m,U a2,U b2,const uint32_t*key2,const U*aa2,const U*bb2,U m2,double seconds,CGResult*out){auto t=Clock::now();try{auto x=(CG*)h;auto L=x->rates(a,b,key,aa,bb,m),H=x->rates(a2,b2,key2,aa2,bb2,m2);auto r=x->score_box(L,H,seconds);*out={r.lo.m,r.lo.e,r.hi.m,r.hi.e,x->named,x->nnz,elapsed(t)};return 0;}catch(...){return 1;}}
 int cg_posterior(void*h,U a,U b,const uint32_t*key,const U*aa,const U*bb,U m,double seconds,double*out,CGPosterior*P){try{auto x=(CG*)h;auto G=x->rates(a,b,key,aa,bb,m);x->posterior(G,out,P,seconds);return 0;}catch(...){return 1;}}
 U cg_contexts(void*h){return ((CG*)h)->C;}
 U cg_csr(void*h){return !((CG*)h)->offsets.empty();}
}
