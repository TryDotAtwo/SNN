// RFA1 native finite seed moments + all-use deterministic edit scorer.
// CPU only. All memory/cost admissions explicit; trusted signed bounded moment ABI.
// No raw corpus included or run. C++17.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <cstring>
#include <new>
#include <stdexcept>
#include <tuple>
#include <vector>
using U=uint64_t; using I=int64_t; using W=__uint128_t; using S=__int128_t;
static constexpr U NIL=~U(0);static constexpr U LIM=uint64_t(INT64_MAX);
static constexpr unsigned P=8,F=4,J=P*F;
static inline U addn(U a,U b){if(a>NIL-b)throw std::overflow_error("size");return a+b;}
static inline U muln(U a,U b){if(b && a>NIL/b)throw std::overflow_error("size");return a*b;}
static inline U ceil128(W n,W d){if(!d)throw std::domain_error("zero");W q=n/d+(n%d!=0);return q>NIL?NIL:U(q);}
static inline U absi(I x){if(x==INT64_MIN)throw std::overflow_error("signed");return x<0?U(-x):U(x);}
struct Seed {
 U upper_bits; U state1; double heuristic;
 uint8_t mode,a,b,oa,ob,nops,pad[2];
};static_assert(sizeof(Seed)==32,"Seed ABI");
struct SeedStats { U records,admitted_records,merges,intervals,field_updates,required_records,scratch_bytes,offers_done; };
static_assert(sizeof(SeedStats)==64,"seed stats ABI");
using Mom=std::array<I,J>;
static void add_chunk(Mom &m,const I* pre,U a,U b) {
 // ABI guarantee: prefix each actual directed field, every subset abs sum<=LIM.
 for(unsigned i=0;i<J;i++)m[i]+=pre[b*J+i]-pre[a*J+i];
}
static inline U group_bound(I rl,I rh,I vl,I loss,U scale,U Q) {
 if(rl>rh || vl<0 || loss<0 || !scale || !Q)throw std::domain_error("moments");
 U R=std::max(absi(rl),absi(rh)),V=U(vl),L=ceil128(U(loss),Q);
 if(!R || !L)return 0;
 if(R>=V)return L;
 // ln 2 >=2/3; safe for unbounded positive common odds.
 U q=ceil128(W(3)*R*R,W(4)*scale*(V-R));return std::min(q,L);
}
static Seed priced(const Mom &one,const I* tot,U state1,U scale,U Q,uint8_t mode,uint8_t a,uint8_t b,uint8_t oa,uint8_t ob,uint8_t nops) {
 U ub=0;double h=0;
 for(unsigned p=0;p<P;p++)for(unsigned s=0;s<2;s++){
  I x[F];for(unsigned k=0;k<F;k++){unsigned j=p*F+k;x[k]=s?one[j]:tot[j]-one[j];}
  U q=group_bound(x[0],x[1],x[2],x[3],scale,Q);ub=addn(ub,q);
  const double r=.5*(double(x[0])+double(x[1])),v=double(x[2]);
  h+=v>0?std::min(double(q),.75*r*r/(double(scale)*v)):double(q);
 }
 return Seed{ub,state1,h,mode,a,b,oa,ob,nops,{0,0}};
}
static void checkdocs(const U* off,U D,U N){
 if(!off||off[0]!=0||off[D]!=N)throw std::domain_error("doc offsets");
 for(U i=1;i<=D;i++)if(off[i]<off[i-1])throw std::domain_error("docs");
}
extern "C" int rfa_seed(const uint8_t* raw,const U* off,U D,U N,
 const I* pre,U scale,U Q,Seed* out,U cap,double seconds,SeedStats* stats) noexcept {
 try {
  if(!stats||!pre||(!raw&&N)||!scale||!Q||scale>LIM||Q>LIM||muln(N,scale)>LIM||muln(addn(N,1),J)>SIZE_MAX/sizeof(I))return -1;
  checkdocs(off,D,N);auto start=std::chrono::steady_clock::now();
  auto exhausted=[&](){return seconds>=0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=seconds;};
  // Full bound for actual observed alphabet, not guessed cap.
  std::array<std::vector<U>,256> pos;std::vector<uint8_t> alpha;std::array<U,256> counts{};
  for(U i=0;i<N;i++)counts[raw[i]]++;
  for(unsigned a=0;a<256;a++)if(counts[a]){alpha.push_back(uint8_t(a));pos[a].reserve(counts[a]);}
  for(U i=0;i<N;i++)pos[raw[i]].push_back(i);
  const U A=alpha.size(),pairs=A*(A?A-1:0)/2,required=4*A+10*pairs;
  // Counter capacities; all merged intervals incl document tails, all 9 maps.
  (void)muln(muln(addn(muln(A,N),muln(addn(A,pairs),D)),9),J);
  *stats={0,0,0,0,0,required,addn(muln(N,sizeof(U)),256*sizeof(std::vector<U>)+2*256*(sizeof(Mom)+sizeof(U))+9*sizeof(Mom)+512*(sizeof(Mom)+sizeof(U)+sizeof(int)+sizeof(unsigned))),0};
  if(cap<required||(!out&&required))return 1; // refuse before any output
  const I* tot=pre+N*J; // all moments, reset at doc boundaries only for state
  auto publish=[&](Seed q){if(q.state1&&q.state1<N){if(stats->records>=cap)throw std::overflow_error("out");out[stats->records++]=q;}};
  auto finish=[&](int status){if(stats->records)std::sort(out,out+stats->records,[](const Seed&a,const Seed&b){if(a.upper_bits!=b.upper_bits)return a.upper_bits>b.upper_bits;if(a.heuristic!=b.heuristic)return a.heuristic>b.heuristic;return std::tie(a.mode,a.a,a.b,a.oa,a.ob,a.nops)<std::tie(b.mode,b.a,b.b,b.oa,b.ob,b.nops);});stats->admitted_records=stats->records;return status;};
  // Static previous-byte partitions. Every byte except doc-start belongs to one previous raw byte.
  std::array<Mom,256> st{};std::array<U,256> sn{};
  for(U d=0;d<D;d++)for(U i=off[d]+(off[d]<off[d+1]);i<off[d+1];i++){
   uint8_t a=raw[i-1];add_chunk(st[a],pre,i,i+1);sn[a]++;
  }
  // All recurrent one/two nonidentity trigger maps. op 1=flip, 2=reset0, 3=reset1.
  auto recur=[&](uint8_t a,uint8_t b,bool pair){
   const unsigned M=pair?9:3;
   std::array<Mom,9> m{};std::array<U,9> n{};
   unsigned fa=0,sa=0,fb=0,sb=0;
   for(unsigned k=0;k<M;k++){
    unsigned oa=pair?k/3+1:k+1,ob=pair?k%3+1:0;
    if(oa==1)fa|=1u<<k;if(oa==3)sa|=1u<<k;
    if(ob==1)fb|=1u<<k;if(ob==3)sb|=1u<<k;
   }
   const auto &pa=pos[a];const auto &pb=pos[b];U i=0,j=0;
   // Quotient all simultaneous state assignments by reachable mask. Aggregate
   // each run vector ONCE, distribute to its constituent models only after all
   // input occurrences. Avoid factor9 in hot per-event fields.
   std::array<int,512> id;id.fill(-1);std::vector<unsigned> masks{0};id[0]=0;
   for(U k=0;k<masks.size();k++)for(unsigned v:{(~masks[k]&fa)|sa,(~masks[k]&fb)|sb})if(id[v]<0){id[v]=int(masks.size());masks.push_back(v);}
   std::vector<Mom> bucket(masks.size());std::vector<U> bc(masks.size());
   auto accumulate=[&](unsigned mask,U l,U r){
    if(l>=r||!mask)return;int k=id[mask];if(k<0)throw std::logic_error("mask");
    add_chunk(bucket[unsigned(k)],pre,l,r);bc[unsigned(k)]+=r-l;stats->intervals++;stats->field_updates+=J;
   };
   for(U d=0;d<D;d++){
    U l=off[d],r=off[d+1];unsigned z=0;
    while((i<pa.size()&&pa[i]<r)||(pair&&j<pb.size()&&pb[j]<r)){
     bool usea=i<pa.size()&&pa[i]<r&&(!pair||j>=pb.size()||pb[j]>=r||pa[i]<pb[j]);
     U t=(usea?pa[i++]:pb[j++])+1;
     accumulate(z,l,t);l=t;z=usea?((~z&fa)|sa):((~z&fb)|sb);stats->merges++;
    }
    accumulate(z,l,r);
   }
   for(U k=1;k<masks.size();k++){unsigned z=masks[k];while(z){unsigned j0=__builtin_ctz(z);z&=z-1;for(unsigned s=0;s<J;s++)m[j0][s]+=bucket[k][s];n[j0]+=bc[k];}}
   for(unsigned k=0;k<M;k++)publish(priced(m[k],tot,n[k],scale,Q,0,a,b,pair?k/3+1:k+1,pair?k%3+1:0,pair?2:1));
  };
  for(uint8_t a:alpha){
   if(exhausted())return finish(2);
   recur(a,0,false);publish(priced(st[a],tot,sn[a],scale,Q,1,a,0,3,0,1));stats->offers_done+=4;
  }
  for(U x=0;x<A;x++)for(U y=x+1;y<A;y++){
   if(exhausted())return finish(2);
   uint8_t a=alpha[x],b=alpha[y];recur(a,b,true);Mom m{};
   for(unsigned k=0;k<J;k++)m[k]=st[a][k]+st[b][k];
   publish(priced(m,tot,sn[a]+sn[b],scale,Q,1,a,b,3,3,2));stats->offers_done+=10;
  }
  return finish(0);
 } catch(const std::bad_alloc&){return -2;}catch(...){return -3;}
}

struct EditStats { U nodes,queries,required_scratch,docs,updates; };
static_assert(sizeof(EditStats)==40,"edit stats ABI");
struct Frame {U u,next,old;};static_assert(sizeof(Frame)==24,"DFS frame ABI");
// Reward table observed byte i,state s (fixed base likelihood, 8 causal bits),
// signed integer score, uniform path error tracked by caller. mode=0 single cell
// (byte,state)->destination; mode=1 entire byte map becomes constant destination.
// Absolute bounded integer contract required: sum_i max_s |reward| + code <= LIM/4.
extern "C" int rfa_all_edits(const uint8_t* raw,const U* off,U D,U N,
 const uint32_t* map,uint32_t K,uint32_t init,const I* reward,int mode,
 I* gain,U gain_cap,U scratch_cap,EditStats* stats) noexcept {
 try {
  if(!stats||!map||(!raw&&N)||(!reward&&N)||!gain||!K||init>=K||(mode!=0&&mode!=1))return -1;
  checkdocs(off,D,N);U Q=mode?1:K,C=muln(256,Q),output=muln(C,K);
  if(gain_cap<output||output>SIZE_MAX/sizeof(I)||muln(N,K)>SIZE_MAX/sizeof(I))return 1;
  for(U i=0;i<256*U(K);i++)if(map[i]>=K)return -1;
  U gross=0,md=0;for(U d=0;d<D;d++)md=std::max(md,off[d+1]-off[d]);
  for(U i=0;i<N;i++){U m=0;for(U s=0;s<K;s++)m=std::max(m,absi(reward[i*K+s]));gross=addn(gross,m);}
  if(gross>LIM/4)return 2; // exact wide fallback
  U nodes=muln(addn(md,1),K),qq=muln(nodes,Q),dd=muln(muln(md,K),K);
  // All independent arena vectors; maximum DFS stack md+1.
  U scratch=0;for(U b:{muln(nodes,3*sizeof(U)),muln(qq,sizeof(U)),muln(dd,sizeof(I)),
    muln(addn(md,1),sizeof(Frame)),muln(C,sizeof(U)),muln(C,sizeof(uint8_t))})scratch=addn(scratch,b);
  *stats={0,0,scratch,D,0};
  if(scratch>scratch_cap||scratch>SIZE_MAX)return 1;
  std::fill(gain,gain+output,0);
  // Reuse peak-sized allocated arrays, capacities checked.
  std::vector<U> head(nodes),sib(nodes),jump(qq),last(C);std::vector<I> tail(nodes),delta(dd);
  std::vector<uint8_t> seen(C);std::vector<Frame> stack;stack.reserve(md+1);
  for(U d=0;d<D;d++){
   U l=off[d],n=off[d+1]-l,V=(n+1)*K;
   if(!n)continue;
   auto cell=[&](U u){U t=u/K,s=u%K;return U(raw[l+t])*Q+(mode?0:s);};
   auto parent=[&](U u){U t=u/K,s=u%K;return (t+1)*K+map[U(raw[l+t])*K+s];};
   std::fill(head.begin(),head.begin()+V,NIL);
   std::fill(sib.begin(),sib.begin()+V,NIL);
   std::fill(last.begin(),last.end(),NIL);
   std::fill(tail.begin()+n*K,tail.begin()+V,0);
   for(U u=n*K;u-->0;){U v=parent(u);tail[u]=reward[l*K+u]+tail[v];sib[u]=head[v];head[v]=u;}
   auto enter=[&](U u){
    U t=u/K,old=NIL;
    if(t<n){U g=cell(u);old=last[g];last[g]=u;}
    if(t){U prev=U(raw[l+t-1])*Q;
     for(U s=0;s<Q;s++)jump[u*Q+s]=last[prev+s];
     stats->queries+=Q;
    }
    stack.push_back(Frame{u,head[u],old});stats->nodes++;
   };
   for(U s=0;s<K;s++){
    enter(n*K+s);
    while(!stack.empty()){
     Frame &f=stack.back();
     if(f.next==NIL){U u=f.u;if(u/K<n)last[cell(u)]=f.old;stack.pop_back();}
     else {U v=f.next;f.next=sib[v];enter(v);}
    }
   }
   for(U u=n*K;u-->0;){
    U t=u/K,s=u%K,b=parent(u);I rb=tail[b];
    for(U j=0;j<K;j++){
     U v=(t+1)*K+j,h=jump[v*Q+(mode?0:s)];
     if(h!=NIL&&(h<=u||h>=n*K))throw std::logic_error("hit");
     delta[u*K+j]=tail[v]-rb+(h==NIL?0:delta[h*K+j]);stats->updates++;
    }
   }
   std::fill(seen.begin(),seen.end(),0);U s=init;
   for(U t=0;t<n;t++){
    U u=t*K+s,g=cell(u);
    if(!seen[g]){seen[g]=1;for(U j=0;j<K;j++)gain[g*K+j]+=delta[u*K+j];}
    s=map[U(raw[l+t])*K+s];
   }
  }
  return 0;
 } catch(const std::bad_alloc&){return -2;}catch(...){return -3;}
}

// Directed fixed-grid log/odds compiler. Host table from certified SHN1
// mantissa chord; Q=2^r, table[i] pair lower/upper, h,u admitted, rounded
// curvature correction. Strict unsigned operand / signed gross check.
// Base probabilities directly in frozen CTE1 interleaved records (or generic
// admitted strided native unsigned32/64). No mandatory ledger copy.
struct BaseABI { const uint8_t* data;U count;uint32_t stride,noff,doff,width; };
static_assert(sizeof(BaseABI)==32,"base ABI");
static bool base_ok(const BaseABI*B,U N){
 return B&&B->data&&N<=NIL/8&&B->count==N*8&&(B->width==4||B->width==8)&&
 B->noff<=B->stride&&B->width<=B->stride-B->noff&&B->doff<=B->stride&&
 B->width<=B->stride-B->doff&&B->count<=SIZE_MAX/B->stride;
}
static inline U base_load(const BaseABI& B,U i,uint32_t o){
 const uint8_t* p=B.data+i*B.stride+o;
 if(B.width==4){uint32_t x;std::memcpy(&x,p,4);return x;}
 U x;std::memcpy(&x,p,8);return x;
}
static inline void base_pair(const BaseABI&B,U i,U &b,U &d){b=base_load(B,i,B.noff);d=base_load(B,i,B.doff);}
struct LogABI {uint32_t h,r,u,pad;U curve;const U* table;};
static_assert(sizeof(LogABI)==32,"log ABI");
static inline I signed128(S x){if(x<-S(LIM)||x>S(LIM))throw std::overflow_error("signed");return I(x);}
static void logword(U n,const LogABI& T,I &l,I &u){
 if(!n||T.h>=63||T.r>=63||T.u>=64||!T.table)throw std::domain_error("log ABI");
 const U base=U(1)<<T.h,Q=U(1)<<T.r;
 unsigned k=63-__builtin_clzll(n);I s=I(k)-T.h;U lo,hi;
 if(s<=0){
  U j=(n<<unsigned(-s))-base;
  lo=T.table[2*j];hi=T.table[2*j+1];
 }else{
  U j=n>>s,i=j-base,rem=n-(j<<s);
  U a=T.table[2*i],b=T.table[2*i+1];
  if(!rem){lo=a;hi=b;}
  else{
   U x,y;
   if(U(s)<=T.u)x=y=rem<<(T.u-unsigned(s));
   else{unsigned z=unsigned(s)-T.u;x=rem>>z;y=x+((x<<z)!=rem);}
   U c=T.table[2*i+2],d=T.table[2*i+3];
   if(c<a||d<b)throw std::domain_error("nonmonotone table");
   W v=W(c-a)*x,w=W(d-b)*y;
   U wlo=U(w>>T.u),whi=wlo+(w!=W(wlo)<<T.u);
   if(v>LIM||w>LIM)throw std::overflow_error("interp word");
   lo=a+U(v>>T.u);hi=std::min(Q,addn(addn(b,whi),T.curve));
  }
 }
 l=signed128(S(k)*Q+lo);u=signed128(S(k)*Q+hi);
 if(l>u)throw std::logic_error("log range");
}
static void gain_bit(U b,U d,U a,U z,bool y,const LogABI &T,I& l,I& h){
 if(!b||b>=d||!a||!z)throw std::domain_error("positive odds/base");
 if(a==z){l=h=0;return;}
 W den=W(a)*b+W(z)*(d-b),num=W(y?a:z)*d;
 if(den>NIL||num>NIL)throw std::overflow_error("ratio word");
 I al,ah,bl,bh;logword(U(num),T,al,ah);logword(U(den),T,bl,bh);
 l=signed128(S(al)-bh);h=signed128(S(ah)-bl);
}
struct Gain {I l,u;};static_assert(sizeof(Gain)==16,"gain ABI");
extern "C" int rfa_group_gain(const uint8_t* raw,const BaseABI* B,U N,
 const U* idx,U n,U a,U z,const LogABI* T,Gain* out)noexcept{
 try{
  if(!raw||!base_ok(B,N)||(!idx&&n)||!T||!out||N>NIL/8)return -1;
  S l=0,h=0;
  for(U j=0;j<n;j++){
   U i=idx[j];if(i>=N*8)return -1;
   U b,d;base_pair(*B,i,b,d);I x,y;gain_bit(b,d,a,z,(raw[i/8]>>(7-i%8))&1,*T,x,y);l+=x;h+=y;
  }
  *out={signed128(l),signed128(h)};return 0;
 }catch(...){return -3;}
}
// Whole fitted readout reward table, exact directed for each byte/state.
// Caller may stream to direct candidate scorer; all-edit requires full table.
extern "C" int rfa_rewards(const uint8_t* raw,const BaseABI* B,U N,
 uint32_t K,const U* odds,const LogABI*T,Gain*out,U cap,U* error)noexcept {
 try{
  if(!raw||!base_ok(B,N)||!odds||!T||!out||!error||!K||N>NIL/8||muln(N,K)>cap)return -1;
  W E=0;
  for(U i=0;i<N;i++){
   U maxe=0;
   for(U s=0;s<K;s++){
    S l=0,h=0;for(unsigned p=0;p<P;p++){
     U j=i*8+p,b,d;base_pair(*B,j,b,d);I x,y;gain_bit(b,d,odds[(s*P+p)*2],odds[(s*P+p)*2+1],(raw[i]>>(7-p))&1,*T,x,y);l+=x;h+=y;
    }
    I a=signed128(l),z=signed128(h);out[i*K+s]={a,z};
    U e=U(S(z)-a);maxe=std::max(maxe,e/2+(e%2!=0));
   }E+=maxe;
  }
  if(E>LIM)return -3;
  *error=U(E);return 0;
 }catch(...){return -3;}
}
// FP derivative is a proposal ONLY, never certified acceptance.
extern "C" int rfa_derivative(const uint8_t* raw,const BaseABI* B,U N,
 const U* idx,U n,U a,U z,double* out)noexcept{
 if(!raw||!base_ok(B,N)||(!idx&&n)||!out||!a||!z||N>NIL/8)return -1;
 long double r=0;
 for(U j=0;j<n;j++){
  U i=idx[j],n0,d0;if(i>=N*8)return -1;base_pair(*B,i,n0,d0);if(!n0||n0>=d0)return -1;
  long double b=n0,d=d0,x=a*b,v=z*(d-b);
  r+=((raw[i/8]>>(7-i%8))&1)-x/(x+v);
 }
 *out=double(r);return 0;
}
// Compile conservative directed per-byte/phase moment prefixes from exact
// word-positive B_t ledger. Signed prefix Rlo/Rhi, variance lower,
// baseline truth logloss upper, all fields at declared common scales.
extern "C" int rfa_moments(const uint8_t* raw,const BaseABI* B,U N,
 U scale,const LogABI*T,I* pre,U count)noexcept{
 try{
  if(!raw||!base_ok(B,N)||!T||!pre||!scale||muln(N,scale)>LIM||N>NIL/8||muln(addn(N,1),J)>count)return -1;
  std::fill(pre,pre+J,0);
  for(U i=0;i<N;i++)for(unsigned p=0;p<P;p++){
   U b,d;base_pair(*B,8*i+p,b,d);if(!b||b>=d)return -1;
   W num=W(b)*scale;U lo=U(num/d),hi=lo+(num%d!=0);
   U vl=U(std::min(W(lo)*(scale-lo),W(hi)*(scale-hi))/scale);
   bool y=(raw[i]>>(7-p))&1;
   I a,c,x,z;logword(y?b:d-b,*T,a,c);logword(d,*T,x,z);
   I e[4]={signed128(S(y?scale:0)-hi),signed128(S(y?scale:0)-lo),I(vl),std::max(I(0),signed128(S(z)-a))};
   for(unsigned k=0;k<F;k++){U j=p*F+k;pre[(i+1)*J+j]=signed128(S(pre[i*J+j])+e[k]);}
  }return 0;
 }catch(...){return -3;}
}
