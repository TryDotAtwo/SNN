// Exact frozen context-row quotient compiler for RFA1. Standalone new binary,
// do not overwrite current actual fit. No raw data or benchmark included.
#include "residual_raw_native.cpp"
#include <unordered_map>
struct Row { U n,d;uint32_t phase,pad; };
static_assert(sizeof(Row)==24,"row ABI");
struct RowKey{
 U n,d;uint32_t phase;
 bool operator==(const RowKey&b)const{return n==b.n&&d==b.d&&phase==b.phase;}
};
struct RowHash{
 size_t operator()(const RowKey&a)const noexcept {
  U x=a.n*UINT64_C(0x9e3779b97f4a7c15)^a.d*UINT64_C(0xbf58476d1ce4e5b9)^a.phase;
  x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;return size_t(x);
 }
};
struct TableStats {U rows,contexts,events,index_bytes;};
static_assert(sizeof(TableStats)==32,"row stats ABI");
static inline uint32_t ctx_raw(const BaseABI&B,U i){uint32_t x;std::memcpy(&x,B.data+i*B.stride,4);return x;}
static constexpr uint32_t CTX_NIL=UINT32_MAX;
static inline bool cte(const BaseABI*B,U N){return base_ok(B,N)&&B->width==4&&B->stride==12&&B->noff==4&&B->doff==8;}
static inline uint32_t gid_load(const void* p,unsigned width,U i){
 if(width==2)return static_cast<const uint16_t*>(p)[i];
 if(width==4)return static_cast<const uint32_t*>(p)[i];
 throw std::domain_error("index width");
}
static inline void gid_store(void* p,unsigned width,U i,uint32_t r){
 if(width==2){if(r>=1u<<16)throw std::overflow_error("16b row");static_cast<uint16_t*>(p)[i]=uint16_t(r);}
 else if(width==4)static_cast<uint32_t*>(p)[i]=r;
 else throw std::domain_error("index width");
}
// Verify EVERY observed context occurrence has same exact (n,d,phase), then
// hash+exact-equality quotient equal rows. Optional compact per-bit row IDs.
// Output buffers caller-owned; context cap itself derived CTE1 header.
extern "C" int rfa_ctx_prepare(const BaseABI* B,U N,uint32_t C,
 Row*rows,U rowcap,uint32_t*ctx,U ctxcap,void*ids,unsigned width,U idcap,TableStats*stats)noexcept{
 try {
  if(!cte(B,N)||!C||rowcap<C||ctxcap<C||!rows||!ctx||!stats||
   (ids&&(idcap<N*8||(width!=2&&width!=4)||(width==2&&C>(1u<<16)))))return -1;
  *stats={0,0,0,ids?muln(N*8,width):0};
  std::fill(ctx,ctx+C,CTX_NIL);
  std::unordered_map<RowKey,uint32_t,RowHash> H;H.reserve(C);
  for(U i=0;i<N*8;i++){
   uint32_t c=ctx_raw(*B,i);if(c>=C)return -1;U n,d;base_pair(*B,i,n,d);
   if(!n||n>=d)return -1;uint32_t phase=uint32_t(i%8);
   uint32_t r=ctx[c];
   if(r==CTX_NIL){
    RowKey k{n,d,phase};auto q=H.find(k);
    if(q==H.end()){
     if(stats->rows>=rowcap||stats->rows>=CTX_NIL)return -1;
     r=uint32_t(stats->rows++);rows[r]=Row{n,d,phase,0};H.emplace(k,r);
    }else r=q->second;
    ctx[c]=r;stats->contexts++;
   }else if(rows[r].n!=n||rows[r].d!=d||rows[r].phase!=phase)return 2; // fall back actual event grouping/old path, never claim same context
   if(ids)gid_store(ids,width,i,r);stats->events++;
  }
  return 0;
 }catch(const std::bad_alloc&){return -2;}catch(...){return -3;}
}
static inline uint32_t actual_gid(const BaseABI&B,const uint32_t*ctx,U C,const void*ids,unsigned width,U i,U J){
 uint32_t r;
 if(ids)r=gid_load(ids,width,i);
 else {uint32_t c=ctx_raw(B,i);if(c>=C)throw std::domain_error("context");r=ctx[c];}
 if(r>=J)throw std::domain_error("row ID");
 return r;
}
extern "C" int rfa_ctx_hist(const uint8_t*raw,const BaseABI*B,U N,
 const uint32_t*ctx,U C,const void*ids,unsigned width,
 U J,const uint32_t*z,uint32_t K,U*out,U cap)noexcept{
 try{
  U E=muln(muln(K,J),2);
  if(!cte(B,N)||!raw||!ctx||!J||!z||!K||!out||cap<E||E>SIZE_MAX/sizeof(U))return -1;
  std::fill(out,out+E,0);
  for(U i=0;i<N;i++){
   U s=z[i];if(s>=K)return -1;U*H=out+s*J*2;
   for(unsigned p=0;p<8;p++){
    U r=actual_gid(*B,ctx,C,ids,width,i*8+p,J);
    H[2*r+((raw[i]>>(7-p))&1)]++;
   }
  }return 0;
 }catch(...){return -3;}
}
extern "C" int rfa_ctx_gain(const Row*rows,const U*counts,U J,unsigned mask,U a,U b,const LogABI*T,Gain*out)noexcept{
 try{
  if(!rows||!counts||!T||!out||mask>255||!a||!b)return -1;
  S l=0,h=0;
  for(U j=0;j<J;j++){
   if(rows[j].phase>=8)return -1;if(!(mask>>rows[j].phase&1))continue;
   U n=rows[j].n,d=rows[j].d;
   for(unsigned y=0;y<2;y++)if(counts[2*j+y]){
    I x,z;gain_bit(n,d,a,b,y,*T,x,z);
    l+=S(counts[2*j+y])*x;h+=S(counts[2*j+y])*z;
   }
  }
  *out={signed128(l),signed128(h)};return 0;
 }catch(...){return -3;}
}
extern "C" int rfa_ctx_deriv(const Row*rows,const U*counts,U J,unsigned mask,U a,U b,double*out)noexcept{
 if(!rows||!counts||!out||mask>255||!a||!b)return -1;
 long double r=0;
 for(U j=0;j<J;j++){
  if(rows[j].phase>=8)return -1;if(!(mask>>rows[j].phase&1))continue;
  U c0=counts[2*j],c1=counts[2*j+1];if(!c0&&!c1)continue;
  long double x=(long double)a*rows[j].n,v=(long double)b*(rows[j].d-rows[j].n);
  r+=(long double)c1-((long double)c0+c1)*x/(x+v);
 }
 *out=double(r);return 0;
}
extern "C" int rfa_ctx_rewards(const uint8_t*raw,const BaseABI*B,U N,const uint32_t*ctx,U C,const void*ids,unsigned width,
 const Row*rows,U J,uint32_t K,const U*odds,const LogABI*T,Gain*G,U Gcap,Gain*lookup,U Lcap,U*error)noexcept{
 try{
  U m=muln(N,K),q=muln(muln(J,K),2);
  if(!cte(B,N)||!raw||!ctx||!rows||!K||!J||!odds||!T||!G||!lookup||!error||m>Gcap||q>Lcap)return -1;
  for(U s=0;s<K;s++)for(U j=0;j<J;j++){
   U p=rows[j].phase;if(p>=8)return -1;U a=odds[2*(s*8+p)],b=odds[2*(s*8+p)+1];
   for(unsigned y=0;y<2;y++){Gain&v=lookup[2*(s*J+j)+y];gain_bit(rows[j].n,rows[j].d,a,b,y,*T,v.l,v.u);}
  }
  W E=0;
  for(U i=0;i<N;i++){
   U maxe=0;uint32_t id[8];
   for(unsigned p=0;p<8;p++)id[p]=actual_gid(*B,ctx,C,ids,width,i*8+p,J);
   for(U s=0;s<K;s++){
    S l=0,h=0;
    for(unsigned p=0;p<8;p++){
     const Gain&v=lookup[2*(s*J+id[p])+((raw[i]>>(7-p))&1)];l+=v.l;h+=v.u;
    }
    I a=signed128(l),b=signed128(h);G[i*K+s]={a,b};U e=U(S(b)-a);maxe=std::max(maxe,e/2+(e%2!=0));
   }E+=maxe;
  }
  if(E>LIM)return -3;*error=U(E);return 0;
 }catch(...){return -3;}
}
extern "C" int rfa_ctx_moments(const uint8_t*raw,const BaseABI*B,U N,const uint32_t*ctx,U C,const void*ids,unsigned width,
 const Row*rows,U J,U scale,const LogABI*T,I*pre,U cap,I*lookup,U Lcap)noexcept{
 try{
  if(!cte(B,N)||!raw||!ctx||!rows||!J||!scale||muln(N,scale)>LIM||!T||!pre||!lookup||
    muln(addn(N,1),32)>cap||muln(J,8)>Lcap)return -1;
  for(U j=0;j<J;j++){
   U n=rows[j].n,d=rows[j].d;if(!n||n>=d)return -1;
   W v=W(n)*scale;U lo=U(v/d),hi=lo+(v%d!=0);
   U vl=U(std::min(W(lo)*(scale-lo),W(hi)*(scale-hi))/scale);
   for(unsigned y=0;y<2;y++){
    I a,c,x,z;logword(y?n:d-n,*T,a,c);logword(d,*T,x,z);
    I*R=lookup+8*j+4*y;
    R[0]=signed128(S(y?scale:0)-hi);R[1]=signed128(S(y?scale:0)-lo);R[2]=I(vl);R[3]=std::max(I(0),signed128(S(z)-a));
   }
  }
  std::fill(pre,pre+32,0);
  for(U i=0;i<N;i++)for(unsigned p=0;p<8;p++){
   U j=actual_gid(*B,ctx,C,ids,width,i*8+p,J);const I*R=lookup+8*j+4*((raw[i]>>(7-p))&1);
   for(unsigned k=0;k<4;k++){U a=4*p+k;pre[(i+1)*32+a]=signed128(S(pre[i*32+a])+R[k]);}
  }return 0;
 }catch(...){return -3;}
}

// Exact derivative sign intervals, shared fixed scale chosen by total events.
extern "C" int rfa_ctx_deriv_interval(const Row*rows,const U*counts,U J,unsigned mask,U a,U b,U scale,Gain*out)noexcept{
 try{
  if(!rows||!counts||!out||mask>255||!a||!b||!scale||scale>LIM)return -1;
  S l=0,h=0;W cnt=0;
  for(U j=0;j<J;j++){
   if(rows[j].phase>=8)return -1;if(!(mask>>rows[j].phase&1))continue;
   U n=rows[j].n,d=rows[j].d,c0=counts[2*j],c1=counts[2*j+1];
   if(!n||n>=d)return -1;
   U c=addn(c0,c1);if(!c)continue;cnt+=c;if(cnt>LIM/scale)return 2;
   W x=W(a)*n,z=x+W(b)*(d-n);if(z>NIL||x>NIL)return 2;
   W t=x*scale;U lo=U(t/z),hi=lo+(t%z!=0);
   l+=S(c1)*scale-S(c)*hi;h+=S(c1)*scale-S(c)*lo;
  }
  *out={signed128(l),signed128(h)};return 0;
 }catch(...){return -3;}
}
// Directed fixed-point natural log of A/B, A,B admitted uint64, restricted
// |(A-B)/(A+B)|<=1/2. This covers all adjacent one-ULEB odds: exact grid9915,
// max adjacent ratio65/64, |z|<=1/129. No float/transcendentals, no large
// denominator cross-product without checks, fallback outside admitted scope.
struct Wide {S l,u;};
static constexpr U NATQ=U(1)<<63;
static Wide rel_ln(U A,U B){
 if(!A||!B)throw std::domain_error("positive factor");
 if(A==B)return {0,0};
 U n=A>B?A-B:B-A;W d=W(A)+B;
 if(2*W(n)>d)throw std::domain_error("relative range");
 W x=W(n)*NATQ;U lo=U(x/d),hi=lo+(x%d!=0);
 U lo2=U((W(lo)*lo)>>63),hi2=ceil128(W(hi)*hi,NATQ);
 U pl=lo,ph=hi;W L=0,H=0;
 for(U k=0;;k++){
  U den=2*k+1;
  L+=2*W(pl)/den;H+=ceil128(2*W(ph),den);
  pl=U((W(pl)*lo2)>>63);ph=ceil128(W(ph)*hi2,NATQ);
  U tail=ceil128(2*W(ph)*NATQ,W(den+2)*(NATQ-hi2));
  if(tail<=1){H+=tail;break;}
 }
 return A>B?Wide{S(L),S(H)}:Wide{-S(H),-S(L)};
}
// Adjacent exact-odds comparison log P(c/d)/P(a/b) in natural units.
// q sign 2 = unresolved (must use exact arbitrary integer factor consumer).
extern "C" int rfa_ctx_relative_sign(const Row*rows,const U*counts,U J,unsigned mask,
 U a,U b,U c,U d,int*out)noexcept{
 try{
  if(!rows||!counts||!out||mask>255||!a||!b||!c||!d)return -1;
  W num=W(c)*b,den=W(a)*d;if(num>NIL||den>NIL)return 2;
  Wide v=rel_ln(U(num),U(den));S l=0,h=0;W N=0;
  for(U j=0;j<J;j++){
   if(rows[j].phase>=8)return -1;if(!(mask>>rows[j].phase&1))continue;
   U n=rows[j].n,D=rows[j].d,c0=counts[2*j],c1=counts[2*j+1],C=addn(c0,c1);
   if(!C)continue;if(!n||n>=D)return -1;
   N+=C;if(N>U(1)<<61)return 2;
   W x=W(a)*n+W(b)*(D-n),y=W(c)*n+W(d)*(D-n);
   // Check before the extra normalization multiplier.
   if(x>NIL/d||y>NIL/b)return 2;
   Wide z=rel_ln(U(x)*d,U(y)*b);
   l+=S(C)*z.l+S(c1)*v.l;h+=S(C)*z.u+S(c1)*v.u;
  }
  *out=l>0?1:h<0?-1:l==0&&h==0?0:2;return 0;
 }catch(const std::domain_error&){return 2;}catch(...){return -3;}
}
