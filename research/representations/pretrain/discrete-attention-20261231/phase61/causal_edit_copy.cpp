// Proper shared edit transducer: select uniformly one position of a fully
// past native interval, emit a byte from an arbitrary learned categorical
// row there, otherwise copy identity. Exact prefix/censor marginal.
// General weighted transducer fallback is trie-state composition; this
// specialization uses all masked contexts, not a linguistic rule.
#define main cic_reference_main
#include "causal_interval_copy.cpp"
#undef main
#include <numeric>
struct Key {U p,h;};
struct KeyHash{size_t operator()(Key x)const{return size_t(x.h);}};
struct KeyEq{
 const std::string*raw;U l,j;
 bool operator()(Key a,Key b)const{
  return a.h==b.h&&!std::memcmp(raw->data()+a.p,raw->data()+b.p,j)&&!std::memcmp(raw->data()+a.p+j+1,raw->data()+b.p+j+1,l-j-1);
 }
};
struct Edit {
 Index D;U K;std::vector<std::vector<std::vector<uint32_t>>> H;
 std::vector<U>pow,pre;
 Edit(std::string raw,U k):D(std::move(raw)),K(k){}
 void build(const std::string&e,Clock::time_point t,double sec){
  D.base(e);U n=D.raw.size();if(!K||K>n)throw std::domain_error("K");
  // Hash only determines lookup bucket; equality checks both exact parts.
  U B=0x9e3779b185ebca87ULL;pow.resize(K+1,1);pre.resize(n+1);
  for(U k=1;k<=K;k++)pow[k]=pow[k-1]*B;
  for(U i=0;i<n;i++)pre[i+1]=pre[i]*B+uint8_t(D.raw[i])+1;
  auto sub=[&](U i,U l){return pre[i+l]-pre[i]*pow[l];};
  H.resize(K);
  for(U l=1;l<=K;l++){
   if(elapsed(t)>sec)throw std::runtime_error("deadline");D.append_length();H[l-1].resize(l);
   for(U j=0;j<l;j++){
    if(elapsed(t)>sec)throw std::runtime_error("deadline");
    std::unordered_map<Key,uint32_t,KeyHash,KeyEq>M(0,KeyHash{},KeyEq{&D.raw,l,j});M.reserve(n-l+1);
    auto key=[&](U i){return Key{i,sub(i,j)*pow[l-j-1]+sub(i+j+1,l-j-1)};};
    auto&A=H[l-1][j];A.resize(n);
    for(U i=0;i+l<=n;i++){if(i>=l)++M[key(i-l)];auto q=M.find(key(i));if(q!=M.end())A[i]=q->second;}
   }
   std::cout<<"{\"kind\":\"index\",\"l\":"<<l<<",\"elapsed\":"<<elapsed(t)<<"}"<<std::endl;
  }
 }
 R score(U a,U b,U c,const std::array<U,256>&Q,Clock::time_point t,double sec)const{
  U n=D.raw.size(),T=a+b+c,V=0;for(U q:Q){if(!q||q>std::numeric_limits<U>::max()-V)throw std::domain_error("proper row");V+=q;}
  if(!a||T<a)throw std::domain_error("gate");std::vector<R>F(n+1);F[0]=one();R tail{};
  for(U i=0;i<n;i++){
   if((i&16383)==0&&elapsed(t)>sec)throw std::runtime_error("deadline");
   if(!i){F[1]=plus(F[1],F[0]);continue;}
   F[i+1]=plus(F[i+1],rat(F[i],a,T));U d=intervals(i,K);R v=one(),B=rat(F[i],b,T),C=rat(F[i],c,T);
   for(U l=1;l<=std::min(K,n-i);l++){
    v=times(v,D.inv[i+l-1]);U cnt=D.M[l-1][i];W ec=0;
    if(c)for(U j=0;j<l;j++)ec+=W(Q[uint8_t(D.raw[i+j])])*H[l-1][j][i];
    if(ec>std::numeric_limits<U>::max())throw std::overflow_error("masked count");
    // Hamming<=1 condition monotone under length extension; if both arms
    // have no matching prefix, no longer full match can exist.
    if(!cnt&&!ec)break;
    R z{};if(cnt&&b)z=plus(z,rat(B,cnt,d));if(ec&&c)z=plus(z,rat(rat(rat(C,U(ec),d),1,l),1,V));F[i+l]=plus(F[i+l],times(z,v));
   }
   U r=n-i;
   if(r<K&&r<=i){
    U id=0;std::vector<U>C0(K+1);std::vector<W>C1(K+1);
    U qs=0;for(U j=i;j<n;j++)qs+=Q[uint8_t(D.raw[j])];
    for(U p=0;p+r<i;p++){
     int mism=0;U jbad=0;
     for(U j=0;j<r;j++)if(D.raw[p+j]!=D.raw[i+j]){jbad=j;if(++mism>1)break;}
     if(mism>1)continue;
     U L=std::min(K,i-p);if(!mism)id+=L-r;
     for(U l=r+1;l<=L;l++){if(!mism)C0[l]++;else C1[l]+=Q[uint8_t(D.raw[i+jbad])];}
    }
    R z{};if(id&&b)z=plus(z,rat(B,id,d));
    if(c)for(U l=r+1;l<=K;l++){
     W w=W(C0[l])*(W(l-r)*V+qs)+C1[l];if(w>std::numeric_limits<U>::max())throw std::overflow_error("censor");
     if(w)z=plus(z,rat(rat(rat(C,U(w),d),1,l),1,V));
    }
    if(z.hi.m){R x=one();for(U j=i;j<n;j++)x=times(x,D.inv[j]);tail=plus(tail,times(z,x));}
   }
  }
  return plus(F[n],tail);
 }
};
static void out(const char*kind,const char*row,U a,U b,U c,R z,double sec){
 std::cout<<"{\"kind\":\""<<kind<<"\",\"row\":\""<<row<<"\",\"a\":"<<a<<",\"b\":"<<b<<",\"c\":"<<c<<",\"lo_m\":"<<z.lo.m<<",\"lo_e\":"<<z.lo.e<<",\"hi_m\":"<<z.hi.m<<",\"hi_e\":"<<z.hi.e<<",\"seconds\":"<<sec<<"}"<<std::endl;
}
int main(int argc,char**argv){
 try{
 if(argc!=7&&argc!=9)throw std::domain_error("raw events K a b seconds [c rowfile]");
 auto t=Clock::now();auto raw=read(argv[1]);U K=std::min<U>(std::stoull(argv[3]),raw.size()),a=std::stoull(argv[4]),b=std::stoull(argv[5]);double sec=std::stod(argv[6]);Edit D(std::move(raw),K);D.build(read(argv[2]),t,sec);
 std::array<U,256>UQ;UQ.fill(1);std::array<U,256>EQ=UQ;for(char x:D.D.raw)EQ[uint8_t(x)]++;
 if(argc==9){U c=std::stoull(argv[7]);auto q=read(argv[8]);if(q.size()!=256*8)throw std::domain_error("row packet");for(int i=0;i<256;i++)EQ[i]=u64(q.data()+8*i);auto v=Clock::now();R z=D.score(a,b,c,EQ,t,sec);out("frozen","actual",a,b,c,z,elapsed(v));return 0;}
 auto v=Clock::now();out("base","uniform",a,b,0,D.score(a,b,0,UQ,t,sec),elapsed(v));
 for(int kind=0;kind<2;kind++){
  auto&Q=kind?EQ:UQ;const char*name=kind?"empirical":"uniform";
  W cap=2*(W(a)+b);for(U d=2;W(d)<=cap&&elapsed(t)<sec;d*=2){
   if(W(a)*d>std::numeric_limits<U>::max()||W(b)*d>std::numeric_limits<U>::max())break;
   U A=a*d,B=b*(d-1),C=b,G=std::gcd(A,std::gcd(B,C));A/=G;B/=G;C/=G;v=Clock::now();
   try{auto z=D.score(A,B,C,Q,t,sec);out("score",name,A,B,C,z,elapsed(v));}catch(const std::runtime_error&e){if(std::string(e.what())=="deadline")break;throw;}
   if(d>std::numeric_limits<U>::max()/2)break;
  }
 }
 std::cout<<"{\"kind\":\"final\",\"seconds\":"<<elapsed(t)<<",\"named_count_bytes\":"<<D.D.raw.size()*4*K*(K+3)/2<<"}"<<std::endl;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
