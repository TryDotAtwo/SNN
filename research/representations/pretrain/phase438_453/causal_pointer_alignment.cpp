// HQT1 complete-field source scoring: exact positive directed binary endpoints.
// Uniform physical pointer in a cyclic raw prior field including STOP;
// emit mixed old/deterministic symbol, then advance with eta or uniform reset.
// Source-only executable, no acquisition or fitted defaults. CLI below.
// Named work/payload are declared implementation counts, not wall or RSS.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using U=uint64_t; using W=__uint128_t; using I=int64_t; using J=__int128_t;
struct S{U m=0; I e=0;};
struct R{S lo,hi;};
struct Event{uint16_t y;R inv;};
static_assert(sizeof(S)==16 && sizeof(R)==32);
static const S Z{},O{U(1)<<63,-63};
static const R zero{Z,Z},one{O,O};
struct Fail{const char*why;bool resource;};
static I exponent(J e){
 if(e<std::numeric_limits<I>::min()||e>std::numeric_limits<I>::max())throw Fail{"exponent",true};
 return I(e);
}
static U u64(W x){if(x>UINT64_MAX)throw Fail{"extent",true};return U(x);}
static size_t size(W x){if(x>SIZE_MAX)throw Fail{"extent",true};return size_t(x);}
static unsigned bits(W a){
 U h=U(a>>64),l=U(a);return h?128u-unsigned(__builtin_clzll(h)):l?64u-unsigned(__builtin_clzll(l)):0;
}
static S norm(W a,J e,bool up){
 if(!a)return Z;int k=int(bits(a))-64;
 if(k<0){a<<=-k;e+=k;}
 else if(k>0){
  W q=a>>k;if(up&&(a-(q<<k)))++q;a=q;e+=k;
  if(a==(W(1)<<64)){a>>=1;++e;}
 }
 return {U(a),exponent(e)};
}
static bool canon(S s){return s.m?bool(s.m>>63):s.e==0;}
static bool le(S a,S b){return !a.m||(b.m&&(a.e<b.e||(a.e==b.e&&a.m<=b.m)));}
static bool valid(R a){return canon(a.lo)&&canon(a.hi)&&le(a.lo,a.hi);}
static S add(S a,S b,bool up){
 if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)std::swap(a,b);
 J k=J(a.e)-b.e;U q=0;
 if(k>=64)q=up?1:0;
 else{unsigned d=unsigned(k);q=b.m>>d;if(up&&d&&(b.m-(q<<d)))++q;}
 return norm(W(a.m)+q,a.e,up);
}
static S mul(S a,S b,bool up){return a.m&&b.m?norm(W(a.m)*b.m,J(a.e)+b.e,up):Z;}
static S divu(S a,U d,bool up){
 if(!d)throw Fail{"denominator",false};if(!a.m)return Z;
 W w=W(a.m)<<64,q=w/d;if(up&&w%d)++q;return norm(q,J(a.e)-64,up);
}
static R integer(U n){S x=norm(n,0,false);return {x,x};}
static S ratio(S a,U n,U d,bool up){return divu(mul(a,norm(n,0,false),up),d,up);}
using Clock=std::chrono::steady_clock;
struct Stats{
 U work=0,box_ops=0,read_symbols=0,queries=0,hit_visits=0,dense_visits=0,
   index_writes=0,init_cells=0,sparse_fields=0,dense_fields=0,reset_fields=0,
   neutral_fields=0,peak_payload=0,complete=0;
};
struct Meter{
 Stats s;U cap,bytes;double seconds;Clock::time_point start=Clock::now();
 Meter(U w,U b,double t):cap(w),bytes(b),seconds(t){}
 double elapsed()const{return std::chrono::duration<double>(Clock::now()-start).count();}
 void poll(){if(elapsed()>seconds)throw Fail{"deadline",true};}
 void add(U n=1){if(n>cap-s.work)throw Fail{"work",true};s.work+=n;}
 void memory(W n){if(n>bytes)throw Fail{"payload",true};s.peak_payload=std::max(s.peak_payload,U(n));}
 R plus(R a,R b){add();++s.box_ops;return {::add(a.lo,b.lo,false),::add(a.hi,b.hi,true)};}
 R times(R a,R b){add();++s.box_ops;return {mul(a.lo,b.lo,false),mul(a.hi,b.hi,true)};}
 R rat(R a,U n,U d){add();++s.box_ops;return {ratio(a.lo,n,d,false),ratio(a.hi,n,d,true)};}
};
struct Input{
 std::ifstream f;
 explicit Input(const char*path):f(path,std::ios::binary){if(!f)throw Fail{"open",false};}
 void get(char*p,size_t n){
  if(n>size_t(std::numeric_limits<std::streamsize>::max())||!f.read(p,std::streamsize(n)))throw Fail{"truncated",false};
 }
 U word(unsigned n){
  char a[8];get(a,n);U x=0;for(unsigned k=0;k<n;++k)x|=U(uint8_t(a[k]))<<(8*k);return x;
 }
 I signedword(){
  U x=word(8); // Exact two's complement signed little-endian decoding.
  return x<=U(INT64_MAX)?I(x):I(-1)-I(UINT64_MAX-x);
 }
 Event event(){
  uint16_t y=uint16_t(word(2));U lo=word(8),hi=word(8);I el=signedword(),eh=signedword();
  R z{{lo,el},{hi,eh}};
  if(y>256||!valid(z)||!z.lo.m)throw Fail{"event",false};
  return {y,z};
 }
};
struct Params{U ln,ld,en,ed;};
struct Frame{
 std::vector<uint16_t> a;std::vector<Event> e;
 std::array<U,257> counts{};
 U hits=0; W reads=0; // hits saturate only at explicit extent refusal.
 W payload()const{return W(a.capacity())*sizeof(uint16_t)+W(e.capacity())*sizeof(Event)+sizeof(counts);}
 Frame(Input&in,Meter&M){
  U n=in.word(8);if(!n)throw Fail{"empty physical domain",false};
  M.memory(W(n)*2+sizeof(counts));M.add(n);M.s.read_symbols+=n;
  a.resize(size(n));
  M.memory(payload());M.poll();
  for(U i=0;i<n;++i){
   M.poll();uint16_t y=uint16_t(in.word(2));
   if(y>256||(y==256)!=(i+1==n))throw Fail{"prior STOP",false};
   a[i]=y;++counts[y];
  }
  U t=in.word(8);if(!t)throw Fail{"empty query extent",false};
  M.memory(payload()+W(t)*sizeof(Event));M.add(t);M.s.queries+=t;
  e.resize(size(t));M.memory(payload());
  for(U i=0;i<t;++i){
   M.poll();auto x=in.event();if((x.y==256)!=(i+1==t))throw Fail{"query STOP",false};
   e[i]=x;reads+=counts[x.y];
  }
  hits=u64(reads);
 }
};
static U physical(U gauge,U phase,U n){return gauge>=n-phase?gauge-(n-phase):gauge+phase;}
static U stationary(U p,U phase,U n){return p>=phase?p-phase:n-(phase-p);}
static U advance(U p,U n){return p+1==n?0:p+1;}
static void tick(Meter&M){M.poll();}
static R scalar(const Frame&F,const Params&P,Meter&M){
 if(!P.ln){++M.s.neutral_fields;return one;}
 ++M.s.reset_fields;R z=one;
 R a=M.rat(one,P.ld-P.ln,P.ld);
 for(auto x:F.e){
  tick(M);M.add();R c=M.rat(x.inv,P.ln,P.ld);
  c=M.rat(c,F.counts[x.y],F.a.size());
  z=M.times(z,M.plus(a,c));
 }
 return z;
}
// Dense resident gauge. Two complete passes only when 0<eta<1.
// Values initially 1; divide final emitted mass by physical N.
static R dense(const Frame&F,const Params&P,Meter&M){
 const U n=F.a.size(),t=F.e.size();++M.s.dense_fields;
 M.memory(F.payload()+W(n)*sizeof(R));M.add(n);M.s.init_cells+=n;
 std::vector<R> v(size(n),one);M.memory(F.payload()+W(v.capacity())*sizeof(R));
 R a=M.rat(one,P.ld-P.ln,P.ld),sum=zero;
 U phase=0;
 for(U i=0;i<t;++i){
  tick(M);M.add();auto x=F.e[i];R hit=M.plus(a,M.rat(x.inv,P.ln,P.ld));sum=zero;
  U p=phase;
  for(U j=0;j<n;++j,p=advance(p,n)){
   tick(M);M.add();++M.s.dense_visits;
   v[j]=M.times(v[j],F.a[p]==x.y?hit:a);sum=M.plus(sum,v[j]);
  }
  if(i+1<t&&P.en!=P.ed){
   R reset=M.rat(M.rat(sum,P.ed-P.en,P.ed),1,n);
   for(U j=0;j<n;++j){
    tick(M);M.add();++M.s.dense_visits;
    v[j]=M.plus(M.rat(v[j],P.en,P.ed),reset);
   }
  }
  phase=advance(phase,n);
 }
 return M.rat(sum,1,n);
}
// Sparse innovation gauge: x_j=G(B+d_j), S=sum_j (B+d_j).
// t-step permutation is represented by cyclic phase. Let h=lambda*inv/(1-lambda).
// T=S+h*(hit_count*B+sum_hit d_j), d'_j=(1+h)d_j+hB on hits,
// B'=B+(1-eta)T/(eta*N), S'=T/eta, G'=eta*(1-lambda)*G.
// All operations are positive (no subtraction of interval-dependent totals).
static R sparse(const Frame&F,const Params&P,Meter&M){
 const U n=F.a.size(),t=F.e.size();++M.s.sparse_fields;
 constexpr W aux=sizeof(std::array<U,258>)+sizeof(std::array<U,257>);
 M.memory(F.payload()+W(n)*(sizeof(R)+sizeof(U))+aux);
 M.add(u64(W(2)*n+257));M.s.init_cells+=2*n;
 std::vector<R> d(size(n),zero);std::vector<U>post(size(n),0);
 std::array<U,258> off{};std::array<U,257> w{};
 for(unsigned y=0;y<257;++y){off[y+1]=off[y]+F.counts[y];w[y]=off[y];}
 M.memory(F.payload()+W(d.capacity())*sizeof(R)+W(post.capacity())*sizeof(U)+aux);
 for(U p=0;p<n;++p){tick(M);M.add();++M.s.index_writes;post[w[F.a[p]]++]=p;}
 R B=one,S=integer(n),G=M.rat(one,1,n);
 R a=M.rat(one,P.ld-P.ln,P.ld),Gstep=M.rat(a,P.en,P.ed);
 U phase=0;
 for(U i=0;i<t;++i){
  tick(M);M.add();auto x=F.e[i];U lo=off[x.y],hi=off[x.y+1],H=hi-lo;
  R T=S;
  if(H){
   R h=M.rat(x.inv,P.ln,P.ld-P.ln),f=M.plus(one,h),hB=M.times(h,B),sum=zero;
   for(U j=lo;j<hi;++j){
    tick(M);M.add();++M.s.hit_visits;U k=stationary(post[j],phase,n);
    sum=M.plus(sum,d[k]);
    if(i+1<t)d[k]=M.plus(M.times(f,d[k]),hB);
   }
   R Hmass=M.plus(M.rat(B,H,1),sum);
   T=M.plus(S,M.times(h,Hmass));
  }
  if(i+1==t)return M.times(M.times(G,a),T); // terminal observation; transition not needed
  if(P.en!=P.ed){
   B=M.plus(B,M.rat(M.rat(T,P.ed-P.en,P.en),1,n));
   S=M.rat(T,P.ed,P.en);
  }else S=T;
  G=M.times(G,Gstep);phase=advance(phase,n);
 }
 throw Fail{"empty query",false};
}
struct Quote{W dense,sparse,dense_bytes,sparse_bytes;};
static Quote geometry(const Frame&F,const Params&P){
 W n=F.a.size(),t=F.e.size(),h=F.reads;
 // Includes actual full initialization and index fill; overcounts final hit updates.
 // Work unit is a declared visit OR positive box call; not CPU cycle or FLOP.
 W d=2+n+3*t*n+3*t+(P.en==P.ed?0:(t-1)*(3*n+2));
 W s=5+3*n+257+9*t+4*h+(P.en==P.ed?0:4*(t-1));
 return {d,s,F.payload()+n*sizeof(R),
  F.payload()+n*(sizeof(R)+sizeof(U))+sizeof(std::array<U,258>)+sizeof(std::array<U,257>)};
}
static void endpoint(R z){
 std::cout<<"\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e;
}
static void receipt(const Meter&M){
 const auto&s=M.s;
 std::cout<<",\"work\":"<<s.work<<",\"box_ops\":"<<s.box_ops<<",\"read_symbols\":"<<s.read_symbols
 <<",\"query_symbols\":"<<s.queries<<",\"hit_visits\":"<<s.hit_visits<<",\"dense_visits\":"<<s.dense_visits
 <<",\"index_writes\":"<<s.index_writes<<",\"init_cells\":"<<s.init_cells
 <<",\"sparse_fields\":"<<s.sparse_fields<<",\"dense_fields\":"<<s.dense_fields
 <<",\"reset_fields\":"<<s.reset_fields<<",\"neutral_fields\":"<<s.neutral_fields
 <<",\"peak_named_payload\":"<<s.peak_payload<<",\"completed_frames\":"<<s.complete
 <<",\"seconds\":"<<M.elapsed();
}
static U arg(const char*s){
 if(!*s)throw Fail{"integer arg",false};U v=0;
 for(;*s;++s){if(*s<'0'||*s>'9')throw Fail{"integer arg",false};unsigned a=*s-'0';if(v>(UINT64_MAX-a)/10)throw Fail{"integer arg",false};v=10*v+a;}
 return v;
}
int main(int ac,char**av){
 // hqt1 HQT1 lambda_num lambda_den eta_num eta_den auto|sparse|dense work_cap payload_bytes seconds
 if(ac!=10){std::cerr<<"HQT1 lambda_num lambda_den eta_num eta_den auto|sparse|dense work_cap payload_bytes seconds\n";return 1;}
 try{
  Params P{arg(av[2]),arg(av[3]),arg(av[4]),arg(av[5])};
  std::string mode=av[6];double seconds=std::stod(av[9]);
  if(!P.ld||P.ln>=P.ld||!P.ed||P.en>P.ed||
      (mode!="auto"&&mode!="sparse"&&mode!="dense")||!std::isfinite(seconds)||seconds<=0)throw Fail{"parameters",false};
  Meter M(arg(av[7]),arg(av[8]),seconds);R total=one;
  try{
   Input in(av[1]);char head[4];in.get(head,4);
   if(std::string(head,4)!="HQT1")throw Fail{"magic",false};
   U count=in.word(8);if(!count)throw Fail{"frame extent",false};
   for(U i=0;i<count;++i){
    M.poll();Frame F(in,M);R z=one;const char*route="scalar";
    if(!P.ln||!P.en)z=scalar(F,P,M);
    else{
     auto q=geometry(F,P);W remaining=M.cap-M.s.work;
     bool d=q.dense_bytes<=M.bytes&&q.dense+1<=remaining,
          s=q.sparse_bytes<=M.bytes&&q.sparse+1<=remaining;
     bool use_sparse=mode=="sparse"||(mode=="auto"&&s&&(!d||q.sparse<q.dense));
     if(use_sparse){if(!s)throw Fail{"sparse admission",true};route="sparse";z=sparse(F,P,M);}
     else{if(!d)throw Fail{"dense admission",true};route="dense";z=dense(F,P,M);}
    }
    if(!valid(z)||!z.lo.m)throw Fail{"score",true};
    R next=M.times(total,z);M.poll();total=next;++M.s.complete;
    std::cout<<"{\"kind\":\"frame\",\"index\":"<<i<<",\"prior\":"<<F.a.size()<<",\"query\":"<<F.e.size()
     <<",\"hits\":"<<F.hits<<",\"route\":\""<<route<<"\",";endpoint(z);std::cout<<"}\n";
   }
   if(in.f.peek()!=std::char_traits<char>::eof())throw Fail{"trailing bytes",false};
   if(in.f.bad())throw Fail{"read",false};M.poll();
   std::cout<<"{\"kind\":\"final\",\"complete\":true,";endpoint(total);receipt(M);std::cout<<"}\n";return 0;
  }catch(const Fail&e){
   std::cout<<"{\"kind\":\"final\",\"complete\":false,\"reason\":\""<<e.why<<"\"";receipt(M);std::cout<<"}\n";return e.resource?2:1;
  }catch(const std::bad_alloc&){
   std::cout<<"{\"kind\":\"final\",\"complete\":false,\"reason\":\"allocation\"";receipt(M);std::cout<<"}\n";return 2;
  }
 }catch(const Fail&e){std::cerr<<e.why<<"\n";return e.resource?2:1;}
 catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}

