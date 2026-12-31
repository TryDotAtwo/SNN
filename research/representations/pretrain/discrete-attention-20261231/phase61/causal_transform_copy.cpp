// General invertible length-preserving byte transformations of a past
// source interval, with physically priced shared categorical operation gate.
// Atomic transpositions generate the entire permutation group; the native
// scorer accepts arbitrary supplied sparse bijections, not a case rule.
#define main cic_reference_main
#include "causal_interval_copy.cpp"
#undef main
#include <numeric>
using Perm=std::array<unsigned char,256>;
static Perm identity(){Perm p;for(int i=0;i<256;i++)p[i]=i;return p;}
static Perm inverse_perm(const Perm&p){Perm z{};std::array<bool,256>s{};for(int i=0;i<256;i++){if(s[p[i]])throw std::domain_error("not bijective");s[p[i]]=true;z[p[i]]=i;}return z;}
static std::string map_bytes(const std::string&s,const Perm&p){std::string t=s;for(char&x:t)x=char(p[uint8_t(x)]);return t;}
struct Transform {
 Perm p;std::string invraw;std::vector<std::vector<uint32_t>> M;
 Transform(Perm p,const std::string&raw):p(p),invraw(map_bytes(raw,inverse_perm(p))){}
};
static std::vector<std::vector<uint32_t>> transform_index(const std::string&raw,const std::string&query,U K,Clock::time_point t,double budget){
 U n=raw.size();std::vector<std::vector<uint32_t>>M;M.reserve(K);
 for(U l=1;l<=K;l++){
  if(elapsed(t)>budget)throw std::runtime_error("deadline");
  std::unordered_map<std::string_view,uint32_t>H;H.reserve(n-l+1);std::vector<uint32_t>A(n);
  for(U i=0;i+l<=n;i++){
   if(i>=l)++H[std::string_view(raw.data()+i-l,l)];
   auto q=H.find(std::string_view(query.data()+i,l));if(q!=H.end())A[i]=q->second;
  }
  M.push_back(std::move(A));
 }
 return M;
}
// Complete and censored prefix ratio for arbitrary dictionary of fixed
// bijections. Source counts are raw past; inverse target is only a scoring
// convenience. One positive contribution per destination and same gate.
static R score_transform(const Index&D,const std::vector<Transform>&X,const std::vector<U>&ticks,U a,U K,Clock::time_point t,double budget){
 U n=D.raw.size(),T=a;for(U x:ticks){if(x>std::numeric_limits<U>::max()-T)throw std::overflow_error("gate");T+=x;}
 if(!a||!K||K>n||X.size()!=ticks.size())throw std::domain_error("gate/domain");
 for(const auto &x:X)if(x.M.size()<K)throw std::domain_error("index");
 std::vector<R>F(n+1);F[0]=one();R tail{};
 for(U i=0;i<n;i++){
  if((i&16383)==0&&elapsed(t)>budget)throw std::runtime_error("deadline");
  if(!i){F[1]=plus(F[1],F[0]);continue;}
  F[i+1]=plus(F[i+1],rat(F[i],a,T));U d=intervals(i,K);R v=one();
  for(U l=1;l<=std::min(K,n-i);l++){
   v=times(v,D.inv[i+l-1]);W c=0;for(size_t j=0;j<X.size();j++)c+=W(ticks[j])*X[j].M[l-1][i];
   if(!c)break;
   if(c>std::numeric_limits<U>::max())throw std::overflow_error("count");
   F[i+l]=plus(F[i+l],times(rat(rat(F[i],U(c),T),1,d),v));
  }
  U r=n-i;
  if(r<K&&r<=i){
   W c=0;for(size_t j=0;j<X.size();j++)if(ticks[j]){
    U z=0;for(U p=0;p+r<i;p++)if(!std::memcmp(D.raw.data()+p,X[j].invraw.data()+i,r)){U L=std::min(K,i-p);if(L>r)z+=L-r;}c+=W(ticks[j])*z;
   }
   if(c>std::numeric_limits<U>::max())throw std::overflow_error("censor count");
   if(c){R z=one();for(U j=i;j<n;j++)z=times(z,D.inv[j]);tail=plus(tail,times(rat(rat(F[i],U(c),T),1,d),z));}
  }
 }
 return plus(F[n],tail);
}
struct Pair {int a,b;W support;};
// Causal predictor context is available before observed byte. Derive pair
// proposals from empirical exchangeable response counts in SAME learned
// causal state, no known linguistic/case semantics. Rank only.
static std::vector<Pair> proposals(const std::string&raw,const std::string&events){
 std::unordered_map<uint32_t,std::array<U,256>>H;std::array<U,256>counts{};
 for(U i=0;i<raw.size();i++){uint32_t ctx=u32(events.data()+48+96*i);uint8_t x=raw[i];H[ctx][x]++;counts[x]++;}
 std::array<std::array<W,256>,256>P{};
 for(auto &[k,c]:H)for(int a=0;a<256;a++)if(c[a])for(int b=a+1;b<256;b++)if(c[b])P[a][b]+=W(c[a])*c[b];
 std::vector<Pair>V;
 for(int a=0;a<256;a++)if(counts[a])for(int b=a+1;b<256;b++)if(counts[b])V.push_back({a,b,P[a][b]});
 std::sort(V.begin(),V.end(),[](auto a,auto b){if(a.support!=b.support)return a.support>b.support;if(a.a!=b.a)return a.a<b.a;return a.b<b.b;});return V;
}
static void emit(const char*kind,int x,int y,U a,U b,U c,R z,double sec){
 std::cout<<"{\"kind\":\""<<kind<<"\",\"x\":"<<x<<",\"y\":"<<y<<",\"a\":"<<a<<",\"b\":"<<b<<",\"c\":"<<c<<",\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e<<",\"seconds\":"<<sec<<"}"<<std::endl;
}
int main(int argc,char**argv){
 try{
  // Fit: raw events K incumbent literal/identity ticks seconds. Frozen
  // future evaluator receives the exact same declared permutation/gates.
  if(argc!=7 && argc!=10)throw std::domain_error("raw events K a b seconds [x y c]");
  auto t=Clock::now();Index D(read(argv[1]));auto events=read(argv[2]);D.base(events);
  U K=std::min<U>(std::stoull(argv[3]),D.raw.size()),a=std::stoull(argv[4]),b=std::stoull(argv[5]);double budget=std::stod(argv[6]);
  if(!K||!a)throw std::domain_error("K/gate");
  std::vector<Transform>X;X.emplace_back(identity(),D.raw);X[0].M=transform_index(D.raw,X[0].invraw,K,t,budget);
  if(argc==10){int x=std::stoi(argv[7]),y=std::stoi(argv[8]);U c=std::stoull(argv[9]);if(x<0||x>255||y<0||y>255||x==y||!c)throw std::domain_error("permutation");Perm p=identity();std::swap(p[x],p[y]);X.emplace_back(p,D.raw);X[1].M=transform_index(D.raw,X[1].invraw,K,t,budget);auto v=Clock::now();auto z=score_transform(D,X,{b,c},a,K,t,budget);emit("frozen",x,y,a,b,c,z,elapsed(v));return 0;}
  auto v=Clock::now();R base=score_transform(D,X,{b},a,K,t,budget);emit("base",-1,-1,a,b,0,base,elapsed(v));
  auto P=proposals(D.raw,events);std::cout<<"{\"kind\":\"proposal\",\"count\":"<<P.size()<<",\"prepared_seconds\":"<<elapsed(t)<<"}"<<std::endl;
  double prev=0;U accepted=0;
  for(auto p:P){
   // Actual last complete candidate cost predicts whether another can fit;
   // unvisited permutations remain unresolved, not excluded.
   if(elapsed(t)+prev>budget)break;v=Clock::now();
   try{
    Perm q=identity();std::swap(q[p.a],q[p.b]);X.emplace_back(q,D.raw);X[1].M=transform_index(D.raw,X[1].invraw,K,t,budget);
    // Copy operation birth splits the current native-copy mass, not
    // literal mass. Distinct dyadic ticket proposals, full raw acceptance
    // left to frozen Python ledger including actual operation wire.
    for(U d=2;d<=2*(a+b)&&elapsed(t)<budget;d*=2){
     if(a>std::numeric_limits<U>::max()/d||b>std::numeric_limits<U>::max()/d)break;
     U aa=a*d,bb=b*(d-1),cc=b;U G=std::gcd(aa,std::gcd(bb,cc));aa/=G;bb/=G;cc/=G;auto w=Clock::now();
     auto z=score_transform(D,X,{bb,cc},aa,K,t,budget);emit("score",p.a,p.b,aa,bb,cc,z,elapsed(w));
    }
    ++accepted;X.pop_back();
   }catch(const std::runtime_error&e){if(X.size()>1)X.pop_back();if(std::string(e.what())=="deadline")break;throw;}
   prev=elapsed(v);
  }
  std::cout<<"{\"kind\":\"final\",\"permutations_complete\":"<<accepted<<",\"seconds\":"<<elapsed(t)<<",\"named_counter_bytes_per_op\":"<<K*D.raw.size()*4<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
