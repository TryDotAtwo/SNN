// Exact compact MEM1 pure SSA column operations and integer-gauged raw chart.
// No fitted parameters or corpus in this source.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <limits>
#include <memory>
#include <gmpxx.h>
using U=uint64_t;using UI=uint32_t;using W=__uint128_t;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct Refuse:std::runtime_error{using std::runtime_error::runtime_error;};
static W addw(W a,W b){if(b>~W(0)-a)throw Refuse("native envelope overflow");return a+b;}
static W mulw(W a,W b){if(a&&b>~W(0)/a)throw Refuse("native envelope overflow");return a*b;}
static U ck(W x){if(x>UINT64_MAX||x>SIZE_MAX)throw Refuse("semantic native width");return U(x);}
static void checktime(Clock::time_point t,double sec){if(sec>=0&&elapsed(t)>=sec)throw Refuse("semantic deadline");}
static_assert(sizeof(unsigned long)==8,"GMP u64 ABI");
struct Desc{U axis,kind,width,count;const uint8_t*data;};
struct ColInfo{U axis=0,width=0,count=0,bytes=0,maxlen=0,overflow=0;double seconds=0;};
static_assert(sizeof(Desc)==40&&sizeof(ColInfo)==56);
static U count_axis(U a,U H,U M){
 if(!H||!M||a>3)throw Refuse("column axis");
 return a==0?1:a==1?H:a==2?M:ck(W(H)*M);
}
static void valid(const Desc&d,U H,U M,U kind){
 if(d.kind!=kind||d.count!=count_axis(d.axis,H,M)||!d.data)throw Refuse("column ABI");
 if(kind==0){if(d.width)throw Refuse("bit width");}
 else if(d.width!=1&&d.width!=2&&d.width!=4&&d.width!=8)throw Refuse("word width");
}
static U idx(const Desc&d,U axis,U e,U M){
 if(!d.axis)return 0;if(d.axis==axis)return e;
 if(axis!=3)throw Refuse("dependency axis");
 return d.axis==1?e/M:d.axis==2?e%M:e;
}
static bool getbit(const Desc&d,U axis,U e,U M){U i=idx(d,axis,e,M);return (d.data[i>>3]>>(i&7))&1u;}
static U getword(const Desc&d,U axis,U e,U M){
 U i=idx(d,axis,e,M),z=0;const uint8_t*p=d.data+i*d.width;
 for(U j=0;j<d.width;j++)z|=U(p[j])<<(8*j);return z;
}
static bool bitat(const uint8_t*p,U i){return (p[i>>3]>>(i&7))&1u;}
static void setbit(uint8_t*p,U i,bool b){uint8_t m=uint8_t(1u<<(i&7));if(b)p[i>>3]|=m;else p[i>>3]&=uint8_t(~m);}
static U wlen(U code){return code?63-__builtin_clzll(code):0;}
template<class Get>static U reduce_axis(U axis,U H,U M,U n,Get get){
 U x=get(0);bool c=true,h=true,m=true;
 for(U e=0;e<n;e++){
  U y=get(e);if(y!=x)c=false;
  if(axis==3){if(y!=get((e/M)*M))h=false;if(y!=get(e%M))m=false;}
 }
 if(c)return 0;if(axis==3&&h)return 1;if(axis==3&&m)return 2;return axis;
}
static void reduce_bits(uint8_t*p,U axis,U H,U M,U n,ColInfo&out){
 U a=reduce_axis(axis,H,M,n,[&](U e)->U{return bitat(p,e);}),k=count_axis(a,H,M);
 if(a!=axis&&a==1)for(U e=0;e<k;e++)setbit(p,e,bitat(p,e*M));
 // memory projection already the first M bits; constant first bit.
 if(k&7)p[k>>3]&=uint8_t((1u<<(k&7))-1);
 out.axis=a;out.width=0;out.count=k;out.bytes=(k+7)/8;out.maxlen=0;
}
static void reduce_words(U*p,U axis,U H,U M,U n,ColInfo&out){
 U a=reduce_axis(axis,H,M,n,[&](U e){return p[e];}),k=count_axis(a,H,M),mx=0;
 auto at=[&](U e){return a==1&&axis==3?e*M:e;};
 for(U e=0;e<k;e++)mx=std::max(mx,p[at(e)]);
 U width=mx<=UINT8_MAX?1:mx<=UINT16_MAX?2:mx<=UINT32_MAX?4:8;
 auto*d=reinterpret_cast<uint8_t*>(p);
 for(U e=0;e<k;e++){U z=p[at(e)];for(U j=0;j<width;j++)d[e*width+j]=uint8_t(z>>(8*j));}
 out.axis=a;out.width=width;out.count=k;out.bytes=ck(W(k)*width);out.maxlen=wlen(mx);
}
// Actual MEM1 primitive basis, no target arithmetic. Arbitrary join arity.
extern "C" int ms_eval(U tag,const Desc*D,U ar,U H,U M,U Wcap,void*buffer,U bytes,double sec,ColInfo*out)noexcept{
 try{
  if(!out||!buffer||!D||!Wcap)return 2;auto t=Clock::now();U axis=0;
  if(tag==4){if(ar!=2)return 2;for(U j=0;j<ar;j++){valid(D[j],H,M,0);axis|=D[j].axis;}}
  else if(tag==5){if(ar!=1)return 2;valid(D[0],H,M,0);axis=D[0].axis;}
  else if(tag==6){if(ar<2)return 2;for(U j=0;j<ar;j++){valid(D[j],H,M,1);axis|=D[j].axis;}}
  else if(tag==7){if(ar!=3)return 2;valid(D[0],H,M,0);valid(D[1],H,M,1);valid(D[2],H,M,1);axis=D[0].axis|D[1].axis|D[2].axis;}
  else return 2;
  U n=count_axis(axis,H,M);ColInfo z;
  if(tag==4){
   U k=(n+7)/8;if(bytes<k)return 2;auto*p=static_cast<uint8_t*>(buffer);
   // Same (or constant) axes: contiguous bytewise NAND, compiler-vectorizable.
   if((!D[0].axis||D[0].axis==axis)&&(!D[1].axis||D[1].axis==axis)){
    uint8_t a=bitat(D[0].data,0)?255:0,b=bitat(D[1].data,0)?255:0;
    for(U j=0;j<k;j++){if(!(j&65535))checktime(t,sec);p[j]=uint8_t(~((D[0].axis?D[0].data[j]:a)&(D[1].axis?D[1].data[j]:b)));}
   }else{
    std::memset(p,0,k);for(U e=0;e<n;e++){if(!(e&65535))checktime(t,sec);setbit(p,e,!(getbit(D[0],axis,e,M)&&getbit(D[1],axis,e,M)));}
   }
   if(n&7)p[n>>3]&=uint8_t((1u<<(n&7))-1);
   reduce_bits(p,axis,H,M,n,z);
  }else{
   if(W(n)*sizeof(U)>bytes)return 2;auto*p=static_cast<U*>(buffer);
   for(U e=0;e<n;e++){
    if(!(e&65535))checktime(t,sec);
    if(tag==5){p[e]=2+getbit(D[0],axis,e,M);continue;}
    if(tag==7){p[e]=getword(D[getbit(D[0],axis,e,M)?1:2],axis,e,M);continue;}
    // Check entire word length/availability before packed concatenation.
    // Over-width but valid outputs return explicit overflow, not None.
    W total=0;bool avail=true;
    for(U j=0;j<ar;j++){U q=getword(D[j],axis,e,M);if(!q){avail=false;break;}U l=wlen(q);if(!l)throw Refuse("nonempty word code");total+=l;if(total>Wcap){avail=false;break;}}
    if(!avail){p[e]=0;continue;}
    if(total>63){z.overflow=1;z.seconds=elapsed(t);*out=z;return 0;}
    U q=1;
    for(U j=0;j<ar;j++){U v=getword(D[j],axis,e,M),l=wlen(v);q=(q<<l)|(v^(U(1)<<l));}
    p[e]=q;
   }
   reduce_words(p,axis,H,M,n,z);
  }
  z.seconds=elapsed(t);*out=z;return 0;
 }catch(...){return 2;}
}

struct RawPrep{U docs=0,bytes=0,histories=0,states=0,named=0;double seconds=0;};
struct RawStats{U cells=0,matches=0,gauge_bits=0,peak_limbs=0,named_upper=0,result_bits=0;double seconds=0;};
static_assert(sizeof(RawPrep)==48&&sizeof(RawStats)==56);
struct RawHandle{
 U H,M,N,D,maxdoc=0,retained=0;
 std::vector<U>off,num,den,mult,window;std::vector<UI>hist;std::vector<uint8_t>raw;
 RawHandle(const uint8_t*w,U n,const U*o,U docs,const UI*h,const U*a,const U*b,const U*q,U H_,U M_,U memory,double sec):H(H_),M(M_),N(n),D(docs){
  auto t=Clock::now();if(!H||!M||!D||!o||!q||(N&&(!w||!h||!a||!b))||o[0]||o[D]!=N)throw Refuse("raw chart ABI");
  W named=W(D+1)*sizeof(U)+W(D)*sizeof(U)+W(N)*(3*sizeof(U)+sizeof(UI)+sizeof(uint8_t));
  if(named>memory||named>SIZE_MAX)throw Refuse("raw prep named memory");
  off.assign(o,o+D+1);mult.assign(q,q+D);raw.assign(w,w+N);hist.assign(h,h+N);num.assign(a,a+N);den.assign(b,b+N);window.resize(N);
  for(U j=0;j<D;j++){
   if(off[j]>off[j+1]||!mult[j])throw Refuse("raw document");
   maxdoc=std::max(maxdoc,off[j+1]-off[j]);U z=0;
   for(U i=off[j+1];i>off[j];){
    --i;checktime(t,sec);if(raw[i]>1||hist[i]>=H||!num[i]||num[i]>=den[i])throw Refuse("observed positive binary base");
    z=(z>>1)|(U(raw[i])<<62);window[i]=z;
   }
  }
  retained=ck(named);
 }
};
extern "C" void* ms_raw_prepare(const void*w,U n,const U*off,U docs,const UI*hist,const U*num,const U*den,const U*mult,U H,U M,U memory,double sec,RawPrep*out,int*rc)noexcept{
 try{
  if(!out||!rc)return nullptr;*rc=2;auto t=Clock::now();
  auto z=std::make_unique<RawHandle>(static_cast<const uint8_t*>(w),n,off,docs,hist,num,den,mult,H,M,memory,sec);
  *out={docs,n,H,M,z->retained,elapsed(t)};*rc=0;return z.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void ms_raw_free(void*h)noexcept{delete static_cast<RawHandle*>(h);}
struct RawResult{mpz_class n,d;};
static U ubits(U x){return x?64-__builtin_clzll(x):0;}
static U zbits(const mpz_class&x){return mpz_sizeinbase(x.get_mpz_t(),2);}
static void reduce(mpz_class&n,mpz_class&d){
 mpz_class g;mpz_gcd(g.get_mpz_t(),n.get_mpz_t(),d.get_mpz_t());
 if(g!=1){n/=g;d/=g;}
}
extern "C" void* ms_raw_score(void*h,const Desc*word,const Desc*bits,U s,U a,U b,U maxword,U memory,U bitcap,double sec,RawStats*out,int*rc)noexcept{
 try{
  if(!h||!word||!out||!rc||(s&&!bits))return nullptr;*rc=2;auto t=Clock::now();auto&A=*static_cast<RawHandle*>(h);
  if(s>=63||A.M!=(U(1)<<s)||!a||!b||W(a)+b>UINT64_MAX||maxword>63||W(A.N)*A.M>UINT64_MAX)throw Refuse("raw gate/state width");
  valid(*word,A.H,A.M,1);for(U k=0;k<s;k++)valid(bits[k],A.H,A.M,0);
  U G=a+b,P=std::min<U>(A.maxdoc,std::max<U>(1,maxword))+1;
  // Conservative named limb capacity bound: V_i<=prod_{j>=i}G*d_j.
  U maxbits=1;W result_bound=0;
  for(U doc=0;doc<A.D;doc++){
   W z=1;for(U i=A.off[doc];i<A.off[doc+1];i++)z+=ubits(G)+ubits(A.den[i]);
   maxbits=std::max(maxbits,ck(z));if(z>(~W(0)-result_bound)/A.mult[doc])throw Refuse("raw result width");result_bound+=W(A.mult[doc])*z;
  }
  W cells=W(P)*A.M+maxword+1;
  W named=addw(W(A.retained),mulw(cells,sizeof(mpz_class)+((W(maxbits)+63)/64)*8));
  named=addw(named,mulw(W(A.M),2*sizeof(U)+sizeof(uint8_t)));
  named=addw(named,mulw(W(64),result_bound/64+bool(result_bound%64)));
  if(named>memory||named>SIZE_MAX)throw Refuse("raw exact named limb envelope");
  RawStats st;st.gauge_bits=maxbits;st.named_upper=ck(named);
  std::vector<mpz_class>V(size_t(W(P)*A.M)),coef(maxword+1);
  std::vector<U>jump(A.M),next(A.M);std::vector<uint8_t>avail(A.M);
  mpz_class totaln=1,totald=1;
  for(U doc=0;doc<A.D;doc++){
   checktime(t,sec);U l=A.off[doc],r=A.off[doc+1],L=r-l;
   for(U m=0;m<A.M;m++)V[size_t((L%P)*A.M+m)]=1;
   for(U i=r;i>l;){
    --i;checktime(t,sec);U j=i-l,hid=A.hist[i],mx=0;
    for(U m=0;m<A.M;m++){
     U e=hid*A.M+m,q=getword(*word,3,e,A.M);avail[m]=q!=0;jump[m]=0;
     if(!q)continue;U len=wlen(q);if(!len||len>maxword)throw Refuse("packed word extent");
     U age=std::min<U>(len,r-i),pre=(q^(U(1)<<len))>>(len-age);
     if(pre!=(A.window[i]>>(63-age)))continue;
     jump[m]=age;mx=std::max(mx,age);U n=0;
     if(i+age<r)for(U k=0;k<s;k++)n|=U(getbit(bits[k],3,e,A.M))<<k;
     next[m]=n;
    }
    if(mx){coef[1]=mpz_class(b)*A.den[i];for(U d=2;d<=mx;d++)coef[d]=coef[d-1]*G*A.den[i+d-1];}
    mpz_class old=mpz_class(a)*A.num[i],off=mpz_class(G)*A.num[i];
    for(U m=0;m<A.M;m++){
     auto&z=V[size_t((j%P)*A.M+m)];z=V[size_t(((j+1)%P)*A.M+m)]*(avail[m]?old:off);
     U d=jump[m];if(d){z+=coef[d]*V[size_t(((j+d)%P)*A.M+next[m])];++st.matches;}
     ++st.cells;st.peak_limbs=std::max<U>(st.peak_limbs,mpz_size(z.get_mpz_t()));
    }
   }
   mpz_class n=V[0],d=1;
   for(U i=l;i<r;i++)d*=mpz_class(G)*A.num[i];
   reduce(n,d);
   if(bitcap&&addw(addw(W(zbits(totaln)),zbits(totald)),mulw(W(A.mult[doc]),addw(W(zbits(n)),zbits(d))))>bitcap)throw Refuse("raw exact counted product cap");
   mpz_class pn,pd;mpz_pow_ui(pn.get_mpz_t(),n.get_mpz_t(),A.mult[doc]);mpz_pow_ui(pd.get_mpz_t(),d.get_mpz_t(),A.mult[doc]);
   totaln*=pn;totald*=pd;reduce(totaln,totald);
  }
  auto z=std::make_unique<RawResult>();z->n=std::move(totaln);z->d=std::move(totald);st.result_bits=ck(W(zbits(z->n))+zbits(z->d));st.seconds=elapsed(t);*out=st;*rc=0;return z.release();
 }catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void ms_raw_result_free(void*h)noexcept{delete static_cast<RawResult*>(h);}
extern "C" int ms_raw_result_size(void*h,U*n,U*d)noexcept{
 try{if(!h||!n||!d)return 2;auto&a=*static_cast<RawResult*>(h);*n=(zbits(a.n)+7)/8;*d=(zbits(a.d)+7)/8;return 0;}catch(...){return 2;}
}
extern "C" int ms_raw_result_export(void*h,void*n,U nb,void*d,U db)noexcept{
 try{
  if(!h||!n||!d)return 2;auto&a=*static_cast<RawResult*>(h);
  if(nb!=(zbits(a.n)+7)/8||db!=(zbits(a.d)+7)/8)return 2;
  std::memset(n,0,nb);std::memset(d,0,db);size_t k=0;
  mpz_export(n,&k,-1,1,0,0,a.n.get_mpz_t());mpz_export(d,&k,-1,1,0,0,a.d.get_mpz_t());return 0;
 }catch(...){return 2;}
}
