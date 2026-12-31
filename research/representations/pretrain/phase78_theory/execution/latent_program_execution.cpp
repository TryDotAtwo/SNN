// Exact shared finite dyadic instruction DAG evaluator; VM graph is caller supplied.
#include <gmpxx.h>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint64_t; using I=uint32_t; using W=__uint128_t;
static_assert(ULONG_MAX>=UINT64_MAX,"GMP word ABI");
static constexpr I TERM=UINT32_MAX;
struct Refuse:std::runtime_error{using std::runtime_error::runtime_error;};
static W addw(W a,W b){if(b>~W(0)-a)throw Refuse("bound overflow");return a+b;}
static W mulw(W a,W b){if(a&&b>~W(0)/a)throw Refuse("bound overflow");return a*b;}
static size_t sz(U x){if(x>SIZE_MAX)throw Refuse("size");return size_t(x);}
using Clock=std::chrono::steady_clock;
struct Timer{
 Clock::time_point start=Clock::now();double sec;
 explicit Timer(double s):sec(s){}
 void check()const{if(sec>0&&std::chrono::duration<double>(Clock::now()-start).count()>sec)throw Refuse("deadline");}
};
struct Stat{U evaluated,changed,terms,initial_dirty,named_bytes,max_bits,root_values,complete;};
struct Dag{
 I N,R,b;U E,O,T,cap,bitcap; bool ready=false,available=false;
 std::vector<I> key,child,arity,arm,roots,height;
 std::vector<U> no,ro,oo,ticket;
 std::vector<std::vector<I>> parent,byrow;
 std::vector<mpz_class> V,ov;
 std::vector<uint8_t> dirty,has;
 std::vector<I> touched,changes;
 std::vector<int32_t> inc,cand;
 U named=0,maxbits=0;Stat st{};
 Dag(I n,I r,I p,const I*k,const U*nf,const I*ch,const char*const*tt,
     const I*ar,const U*rf,const U*of,const I*aa,const U*tk,
     I nr,const I*rr,U mem,U bits,double sec):N(n),R(r),b(p),cap(mem),bitcap(bits){
  Timer timer(sec);
  if(!N||N==TERM||b>63||!nr||!cap||!bitcap)throw Refuse("dimension");
  E=nf[N];O=rf[R];T=of[O]; if(O>INT32_MAX)throw Refuse("choice width");
  // Preflight fixed arrays + per-node/row headers, queues, retained and overlay chart shells.
  W fixed=addw(mulw(N,3*sizeof(I)+2*sizeof(U)+2*sizeof(mpz_class)+2+6*sizeof(I)+sizeof(std::vector<I>)),mulw(R,3*sizeof(I)+sizeof(U)+sizeof(std::vector<I>)));
  fixed=addw(fixed,mulw(E,2*sizeof(I)));
  fixed=addw(fixed,mulw(O,sizeof(U)));
  fixed=addw(fixed,mulw(T,sizeof(I)+sizeof(U)));
  fixed=addw(fixed,mulw(nr,sizeof(I)));
  fixed=addw(fixed,4096);
  if(fixed>cap)throw Refuse("fixed payload");
  key.assign(k,k+N);no.assign(nf,nf+N+1);if(E)child.assign(ch,ch+sz(E));
  if(R)arity.assign(ar,ar+R);ro.assign(rf,rf+R+1);oo.assign(of,of+sz(O)+1);
  if(T){arm.assign(aa,aa+sz(T));ticket.assign(tk,tk+sz(T));}
  roots.assign(rr,rr+nr);height.assign(N,0);parent.resize(N);byrow.resize(R);
  auto d=U(1)<<b;
  if(no[0]||ro[0]||oo[0])throw Refuse("offset");
  for(I j=0;j<R;j++){
   if(ro[j]>=ro[j+1]||ro[j+1]>O||!arity[j])throw Refuse("row");
   for(U o=ro[j];o<ro[j+1];o++){
    if(oo[o]>=oo[o+1]||oo[o+1]>T)throw Refuse("option");
    W sum=0;I last=0;bool first=true;
    for(U e=oo[o];e<oo[o+1];e++){if(arm[e]>=arity[j]||!ticket[e]||(!first&&arm[e]<=last))throw Refuse("arm");first=false;last=arm[e];sum+=ticket[e];}
    if(sum!=d)throw Refuse("normalization");
   }
   timer.check();
  }
  // Determine exact integer height and conservative GMP payload bound.
  // Terminal strings caller-owned; parse only after checking hex bit upper.
  U tb=1;
  for(I i=0;i<N;i++){
   if(no[i]>no[i+1]||no[i+1]>E)throw Refuse("node offsets");
   if(key[i]==TERM){
    if(no[i]!=no[i+1]||!tt[i])throw Refuse("terminal");
    size_t l=std::strlen(tt[i]);W w=mulw(l,4);if(w>bitcap)throw Refuse("terminal bits");
    tb=std::max(tb,U(w));
   }else{
    I k0=key[i];if(k0>=R||tt[i]||no[i+1]-no[i]!=arity[k0])throw Refuse("node");
    I h=0;for(U e=no[i];e<no[i+1];e++){
     I c=child[e];if(c>=i)throw Refuse("topology");h=std::max(h,height[c]);parent[c].push_back(i);
    }
    if(h==UINT32_MAX)throw Refuse("height");height[i]=h+1;byrow[k0].push_back(i);
   }
   if((i&4095)==0)timer.check();
  }
  for(I r0:roots)if(r0>=N)throw Refuse("root");
  // Vector growth allowance (explicit named capacities); GMP limb overhead
  // and allocator internals remain beyond named accounting.
  W payload=fixed;
  for(auto &a:parent)payload=addw(payload,mulw(a.capacity(),sizeof(I)));
  for(auto &a:byrow)payload=addw(payload,mulw(a.capacity(),sizeof(I)));
  for(I i=0;i<N;i++){
   W z=addw(tb,mulw(b,height[i]));if(z>bitcap||z>ULONG_MAX)throw Refuse("integer bits");
   maxbits=std::max(maxbits,U(z));
   W limbs=addw(z,GMP_NUMB_BITS-1)/GMP_NUMB_BITS;
   payload=addw(payload,mulw(2*sizeof(mp_limb_t),limbs));
  }
  // At most three full-size scratch values for one term/option.
  payload=addw(payload,mulw(4*sizeof(mp_limb_t),(W(maxbits)+GMP_NUMB_BITS-1)/GMP_NUMB_BITS));
  if(payload>cap)throw Refuse("chart payload");named=U(payload);
  V.resize(N);ov.resize(N);dirty.resize(N);has.resize(N);touched.reserve(N);changes.reserve(N);
  inc.assign(R,-2);cand.assign(R,-2);
  for(I i=0;i<N;i++)if(key[i]==TERM){
   if(mpz_set_str(V[i].get_mpz_t(),tt[i],16)||V[i]<0)throw Refuse("terminal integer");
  }
 }
 void clear(){
  for(I i:touched){dirty[i]=0;has[i]=0;} touched.clear();changes.clear();available=false;
 }
 const mpz_class& val(I i,bool overlay)const{return overlay&&has[i]?ov[i]:V[i];}
 void compute(I i,int32_t c,bool overlay,mpz_class&res,Timer&t){
  const I k=key[i]; const U first=ro[k],last=ro[k+1];
  U l=first,h=last;if(c>=0){if(U(c)>=last-first)throw Refuse("choice");l=first+U(c);h=l+1;}else if(c!=-1)throw Refuse("choice");
  mpz_class z,tmp;res=0;bool one=false;
  for(U o=l;o<h;o++){
   z=0;
   for(U e=oo[o];e<oo[o+1];e++){
    I v=child[no[i]+arm[e]];const mpz_class&x=val(v,overlay);if(x==0)continue;
    U sh=U(b)*U(height[i]-1-height[v]);
    mpz_mul_ui(tmp.get_mpz_t(),x.get_mpz_t(),(unsigned long)ticket[e]);
    if(sh)mpz_mul_2exp(tmp.get_mpz_t(),tmp.get_mpz_t(),(mp_bitcnt_t)sh);
    z+=tmp;st.terms++;
    if((st.terms&65535)==0)t.check();
   }
   if(!one||z>res){res.swap(z);one=true;}
  }
  st.evaluated++;
 }
 void run(const int32_t*C,double sec){
  clear();st={};st.named_bytes=named;st.max_bits=maxbits;st.root_values=roots.size();Timer timer(sec);
  if(R)cand.assign(C,C+R);
  for(I j=0;j<R;j++)if(cand[j]<-1||(cand[j]>=0&&U(cand[j])>=ro[j+1]-ro[j]))throw Refuse("choice");
  if(!ready){
   for(I i=0;i<N;i++)if(key[i]!=TERM){compute(i,cand[key[i]],false,ov[i],timer);V[i].swap(ov[i]);}
   // First result can be candidate only; failure leaves ready false and rerun recomputes all.
   inc=cand;ready=true;available=true;st.changed=st.evaluated;st.complete=1;return;
  }
  std::priority_queue<I,std::vector<I>,std::greater<I>> Q;
  auto enqueue=[&](I i){if(!dirty[i]){dirty[i]=1;touched.push_back(i);Q.push(i);}};
  for(I j=0;j<R;j++)if(cand[j]!=inc[j])for(I i:byrow[j])enqueue(i);
  st.initial_dirty=Q.size();
  while(!Q.empty()){
   I i=Q.top();Q.pop();timer.check();compute(i,cand[key[i]],true,ov[i],timer);
   if(ov[i]!=V[i]){has[i]=1;changes.push_back(i);st.changed++;for(I p:parent[i])enqueue(p);}
  }
  available=true;st.complete=1;
 }
 void commit(){
  if(!available)throw Refuse("no candidate");
  for(I i:changes)V[i].swap(ov[i]);inc=cand;clear();
 }
 const mpz_class& root(I j,bool candidate)const{
  if(j>=roots.size()||!ready||(candidate&&!available))throw Refuse("no result");
  return val(roots[j],candidate);
 }
};
static thread_local std::string err;
extern "C" {
const char* ld_error(){return err.c_str();}
void* ld_new(I n,I r,I p,const I*k,const U*nf,const I*ch,const char*const*tt,
 const I*ar,const U*rf,const U*of,const I*aa,const U*tk,I nr,const I*rr,U mem,U bits,double sec){
 try{err.clear();return new Dag(n,r,p,k,nf,ch,tt,ar,rf,of,aa,tk,nr,rr,mem,bits,sec);}catch(const std::exception&e){err=e.what();return nullptr;}
}
void ld_free(void*h){delete static_cast<Dag*>(h);}
int ld_run(void*h,const int32_t*c,double sec,Stat*s){
 auto&d=*static_cast<Dag*>(h);try{err.clear();d.run(c,sec);if(s)*s=d.st;return 1;}catch(const std::exception&e){d.available=false;if(s)*s=d.st;err=e.what();return 0;}
}
int ld_commit(void*h){try{static_cast<Dag*>(h)->commit();return 1;}catch(const std::exception&e){err=e.what();return 0;}}
U ld_root(void*h,I j,int candidate,char*out,U cap,I*height){
 try{auto&d=*static_cast<Dag*>(h);auto&z=d.root(j,candidate);if(height)*height=d.height[d.roots[j]];
 U n=mpz_sizeinbase(z.get_mpz_t(),16)+1;if(out&&cap>=n)mpz_get_str(out,16,z.get_mpz_t());return n;}
 catch(const std::exception&e){err=e.what();return 0;}
}
}
