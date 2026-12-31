// Proper causal source-interval COPY over the already emitted raw prefix.
// Offline matching count compiler uses observed bytes only to evaluate the
// likelihood of that sequence; the generative law depends solely on past.
// Positive binary scaled intervals, outward rounding at each operation.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <chrono>
using U=uint64_t;using W=__uint128_t;using I=int64_t;
struct S { U m=0; I e=0; };
static S norm(W a,I e,bool up){
 if(!a)return {};
 U hi=U(a>>64),lo=U(a);int bits=hi?128-__builtin_clzll(hi):64-__builtin_clzll(lo);
 if(bits<64)return {lo<<(64-bits),e-(64-bits)};
 int k=bits-64;
 W q=a>>k;if(up&&k&&(a-(q<<k)))++q;
 if(q>>64)return {U(1)<<63,e+k+1};
 return {U(q),e+k};
}
static S integer(U x){return norm(x,0,false);}
static S add(S a,S b,bool up){
 if(!a.m)return b;if(!b.m)return a;if(a.e<b.e)std::swap(a,b);
 I k=a.e-b.e;U q=0;
 if(k>=64)q=up?1:0;
 else{q=b.m>>k;if(up&&k&&(b.m-(q<<k)))++q;}
 return norm(W(a.m)+q,a.e,up);
}
static S mul(S a,S b,bool up){if(!a.m||!b.m)return {};return norm(W(a.m)*b.m,a.e+b.e,up);}
static S divu(S a,U d,bool up){if(!d)throw std::domain_error("zero denominator");if(!a.m)return {};W w=W(a.m)<<64;W q=w/d;if(up&&w%d)++q;return norm(q,a.e-64,up);}
static S ratio(S a,U n,U d,bool up){return divu(mul(a,integer(n),up),d,up);}
struct R{S lo,hi;};
static R plus(R a,R b){return {add(a.lo,b.lo,false),add(a.hi,b.hi,true)};}
static R times(R a,R b){return {mul(a.lo,b.lo,false),mul(a.hi,b.hi,true)};}
static R rat(R a,U n,U d){return {ratio(a.lo,n,d,false),ratio(a.hi,n,d,true)};}
static R one(){S s=integer(1);return {s,s};}
static std::string read(const char*p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("open");return {std::istreambuf_iterator<char>(f),{}};}
static U u64(const char*p){U z;std::memcpy(&z,p,8);return z;}
static uint32_t u32(const char*p){uint32_t z;std::memcpy(&z,p,4);return z;}
static U intervals(U i,U K){U k=std::min(i,K);W v=W(k)*i-W(k)*(k-1)/2;if(v>std::numeric_limits<U>::max())throw std::overflow_error("interval count");return U(v);}
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct Index {
 std::string raw;std::vector<std::vector<uint32_t>> M;std::vector<R> inv;
 explicit Index(std::string r):raw(std::move(r)){if(raw.size()>std::numeric_limits<uint32_t>::max())throw std::length_error("counter/exponent ABI");}
 void base(const std::string &events){
  U n=raw.size();if(events.size()!=48+96*n||events.compare(0,4,"CTE1")||u64(events.data()+4)!=8*n)throw std::runtime_error("CTE1");
  inv.resize(n);
  for(U i=0;i<n;i++){R r=one();for(int j=0;j<8;j++){const char*p=events.data()+48+12*(8*i+j);U a=u32(p+4),d=u32(p+8);if(!a||a>=d)throw std::runtime_error("improper base row");U v=((uint8_t(raw[i])>>(7-j))&1)?a:d-a;if(!v||v>d)throw std::runtime_error("base law");r=rat(r,d,v);}inv[i]=r;}
 }
 U append_length(){
  U l=M.size()+1,n=raw.size();if(l>n)return 0;
  std::vector<uint32_t>A(n);std::unordered_map<std::string_view,uint32_t>H;H.reserve(n-l+1);
  U nonzero=0;
  for(U i=0;i+l<=n;i++){
   if(i>=l)++H[std::string_view(raw.data()+i-l,l)];
   auto q=H.find(std::string_view(raw.data()+i,l));if(q!=H.end()){A[i]=q->second;++nonzero;}
  }
  M.push_back(std::move(A));return nonzero;
 }
 R score(U K,U a,U b,Clock::time_point start,double budget)const{
  U n=raw.size();if(!a||!K||K>M.size())throw std::domain_error("invalid frozen gate/index");if(!b)return one();U T=a+b;if(T<a)throw std::overflow_error("gate");
  std::vector<R>F(n+1);F[0]=one();R tail{};
  for(U i=0;i<n;i++){
   if((i&16383)==0&&elapsed(start)>budget)throw std::runtime_error("deadline");
   if(!i){F[i+1]=plus(F[i+1],F[i]);continue;}
   F[i+1]=plus(F[i+1],rat(F[i],a,T));
   U d=intervals(i,K);R copy=rat(F[i],b,T),v=one();U qmax=std::min(K,n-i);
   for(U l=1;l<=qmax;l++){
    v=times(v,inv[i+l-1]);U c=M[l-1][i];if(!c)break;
    F[i+l]=plus(F[i+l],times(rat(copy,c,d),v));
   }
   U r=n-i;
   // Unfinished copies: each source start with matching observed suffix
   // contributes one choice per permitted full length strictly above r.
   if(r<K&&r<=i){
    U c=0;for(U p=0;p+r<i;p++)if(!std::memcmp(raw.data()+p,raw.data()+i,r)){
      U L=std::min(K,i-p);if(L>r)c+=L-r;
    }
    if(c){R z=one();for(U j=i;j<n;j++)z=times(z,inv[j]);tail=plus(tail,times(rat(copy,c,d),z));}
   }
  }
  return plus(F[n],tail);
 }
};
int main(int argc,char**argv){
 try{
 if(argc==8&&std::string(argv[1])=="--frozen"){
  auto t=Clock::now();Index D(read(argv[2]));D.base(read(argv[3]));U K=std::stoull(argv[4]),a=std::stoull(argv[5]),b=std::stoull(argv[6]);double seconds=std::stod(argv[7]);
  if(!K)throw std::domain_error("frozen K positive");
  K=std::min<U>(K,D.raw.size());if(!K){std::cout<<"{\"kind\":\"frozen_empty\",\"lo_m\":9223372036854775808,\"lo_e\":-63,\"hi_m\":9223372036854775808,\"hi_e\":-63}"<<std::endl;return 0;}
  for(U k=1;k<=K;k++){if(elapsed(t)>seconds)throw std::runtime_error("deadline");D.append_length();}
  double pre=elapsed(t);R z=D.score(K,a,b,t,seconds);
  std::cout<<"{\"kind\":\"frozen\",\"K\":"<<K<<",\"a\":"<<a<<",\"b\":"<<b<<",\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e<<",\"index_and_base_seconds\":"<<pre<<",\"score_seconds\":"<<elapsed(t)-pre<<",\"total_seconds\":"<<elapsed(t)<<"}"<<std::endl;return 0;
 }
 if(argc!=6)throw std::runtime_error("raw events max-index-bytes seconds gate-resolution");
 auto t=Clock::now();Index D(read(argv[1]));D.base(read(argv[2]));U budget=std::stoull(argv[3]);double seconds=std::stod(argv[4]);U G=std::stoull(argv[5]),n=D.raw.size();
 // Reserve a measured complete scoring pass before adding additional lengths.
 // Each length's named counter payload exact; hash-map temporary is separately
 // bounded by actual preflight/OS resources in caller.
 if(!n||budget<4*n)throw std::runtime_error("index budget");
 std::vector<U> Ks;double one_cost=0;U Kcap=budget/(4*n);
 for(U k=1;k<=Kcap&&k<=n;k++){
  auto v=Clock::now();U nonzero=D.append_length();double c=elapsed(v);
  if(k==1)one_cost=c;
  if((k&(k-1))==0)Ks.push_back(k);
  std::cout<<"{\"kind\":\"index\",\"K\":"<<k<<",\"nonzero\":"<<nonzero<<",\"seconds\":"<<c<<"}"<<std::endl;
  // No longer complete matches if this length has zero; longer K still
  // changes source choice denominator and censor, so not globally excluded.
  if(!nonzero||elapsed(t)+std::max(c,one_cost)*2*k>seconds)break;
 }
 if(Ks.empty()||Ks.back()!=D.M.size())Ks.push_back(D.M.size());
 // Finite nested candidate menu, dyadic amplitudes from one ticket to
 // approximately full on the observed event-count resolution. No global optimum.
 std::vector<std::pair<U,U>>gate;for(U d=2;d<=G&&d<=std::numeric_limits<U>::max()/2;d*=2){gate.emplace_back(d-1,1);}
 // Prioritize small copy rates and balanced length orders; all exact scoring.
 std::vector<std::pair<U,U>>ordered;
 if(!gate.empty()){
  // Bracket the offered exponent domain before refining it: candidate order
  // only, no probability assumption and no exclusion of unvisited gates.
  ordered.push_back(gate.front());if(gate.size()>1)ordered.push_back(gate.back());
  std::vector<std::pair<size_t,size_t>>Q{{0,gate.size()-1}};
  for(size_t i=0;i<Q.size();i++){auto [l,h]=Q[i];if(h<=l+1)continue;size_t m=l+(h-l)/2;ordered.push_back(gate[m]);Q.push_back({l,m});Q.push_back({m,h});}
 }
 for(auto [a,b]:ordered)for(U k:Ks){
  if(elapsed(t)>seconds)break;
  auto v=Clock::now();try{R z=D.score(k,a,b,t,seconds);std::cout<<"{\"kind\":\"score\",\"K\":"<<k<<",\"a\":"<<a<<",\"b\":"<<b<<",\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e<<",\"seconds\":"<<elapsed(v)<<"}"<<std::endl;}catch(const std::runtime_error&e){if(std::string(e.what())=="deadline")break;throw;}
 }
 std::cout<<"{\"kind\":\"final\",\"K_indexed\":"<<D.M.size()<<",\"seconds\":"<<elapsed(t)<<",\"named_index_bytes\":"<<D.M.size()*4*n<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
