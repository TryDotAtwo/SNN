// Exact source-native inverse residual for shared raw address symbol quotients.
// RQT1 + JLG1 actual TRAIN only; no semantic parser/target in runtime key.
// Same ORIGINAL selected longest raw router, fixed accepted per-query gate.
// Entire source all-miss reverse derivative grouped by minimal equivalence U.
// Candidate quotient Q residual = sum D_U over every U contained in Q.
// This is a neutral smooth cross-donor exposure derivative, NOT full hard
// mapped-longest score, NOT an all-rate or all-symbol-quotient exclusion.
// Full actual mapped-route support/count replay, gate refit and CP required.
#include <gmpxx.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/resource.h>
using U=uint64_t;using I=int64_t;using Clock=std::chrono::steady_clock;
static_assert(sizeof(unsigned long)>=8,"actual GMP unsigned long ABI");
static U get64(const char*p){U x=0;for(unsigned j=0;j<8;j++)x|=U(uint8_t(p[j]))<<(8*j);return x;}
static uint16_t get16(const char*p){return uint16_t(uint8_t(p[0]))|(uint16_t(uint8_t(p[1]))<<8);}
static I geti64(const char*p){U x=get64(p);I y;std::memcpy(&y,&x,8);return y;}
static void put16(std::string&s,unsigned x){s.push_back(char(x&255));s.push_back(char(x>>8));}
static std::string file(const char*p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("file open");return std::string(std::istreambuf_iterator<char>(f),{});}
static U addU(U a,U b){if(b>std::numeric_limits<U>::max()-a)throw std::runtime_error("actual uint64 extent overflow");return a+b;}
static U mulU(U a,U b){if(a&&b>std::numeric_limits<U>::max()/a)throw std::runtime_error("actual uint64 extent overflow");return a*b;}
static U parseu(const char*s){std::string q(s);size_t z=0;if(q.empty()||q[0]=='-')throw std::runtime_error("actual nonnegative input");U x=std::stoull(q,&z);if(z!=q.size())throw std::runtime_error("actual integer input");return x;}
struct Budget{
 U work=0,records=0,maxwork,maxrecords,bits;Clock::time_point start,deadline;
 Budget(U w,U n,U b,double seconds):maxwork(w),maxrecords(n),bits(b),start(Clock::now()){if(!(seconds>0)||!std::isfinite(seconds)||!bits)throw std::runtime_error("actual resource bounds");deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));}
 void tick(U n=1){work=addU(work,n);if(work>maxwork||Clock::now()>deadline)throw std::runtime_error("actual named work/time refusal");}
 void keep(U n){records=addU(records,n);if(records>maxrecords)throw std::runtime_error("actual named source record refusal");}
 void z(const mpz_class&x){if(mpz_sizeinbase(x.get_mpz_t(),2)>bits)throw std::runtime_error("actual integer limb refusal");}
 void q(const mpq_class&x){if(mpz_sizeinbase(mpq_numref(x.get_mpq_t()),2)>bits||mpz_sizeinbase(mpq_denref(x.get_mpq_t()),2)>bits)throw std::runtime_error("actual rational limb refusal");}
};
struct Code{
 const std::string&s;size_t pos=0;
 U byte(){if(pos>=s.size())throw std::runtime_error("truncated actual JLG1");return uint8_t(s[pos++]);}
 U uint(){U x=0;unsigned sh=0;for(;;){U c=byte(),v=c&127;if(sh>=64||(sh==63&&v>1))throw std::runtime_error("JLG1 integer overflow");x|=v<<sh;if(!(c&128)){if(sh&&v==0)throw std::runtime_error("noncanonical JLG1 integer");return x;}sh+=7;}}
 std::string blob(){U n=uint();if(n>s.size()-pos)throw std::runtime_error("truncated JLG1 blob");std::string z=s.substr(pos,size_t(n));pos+=size_t(n);return z;}
};
struct Rate{U p=0,q=1;};
static std::string qkey(U phase,const std::string&k){if(phase>65535)throw std::runtime_error("actual phase key extent");std::string s;put16(s,unsigned(phase));s+=k;return s;}
struct Gates{
 U D=0;std::unordered_map<U,Rate> defaults;std::unordered_map<std::string,Rate> over;
 static Rate readrate(Code&C){U p=C.uint(),q=C.uint();if(!q||p>q)throw std::runtime_error("actual proper JLG1 rate");return {p,q};}
 Gates(const std::string&s,U K,Budget&B):D(0){
  if(s.size()<4||s.compare(0,4,"JLG1"))throw std::runtime_error("actual JLG1");
  Code C{s,4};D=C.uint();for(unsigned j=0;j<4;j++)if(C.byte()!=1)throw std::runtime_error("actual JLG1 law flags");
  U n=C.uint();B.keep(n);for(U i=0;i<n;i++){U j=C.uint();if(j>=K||!defaults.emplace(j,readrate(C)).second)throw std::runtime_error("actual unique phase default");}
  n=C.uint();B.keep(n);for(U i=0;i<n;i++){U j=C.uint();std::string k=C.blob();if(j>=K||k.size()%2||k.size()/2>D)throw std::runtime_error("actual gate key");for(size_t z=0;z<k.size();z+=2)if(get16(k.data()+z)>256)throw std::runtime_error("actual raw gate symbol");if(!over.emplace(qkey(j,k),readrate(C)).second)throw std::runtime_error("actual unique gate override");}
  if(C.pos!=s.size())throw std::runtime_error("trailing JLG1");
 }
 Rate rate(U j,const std::string&k)const{auto a=over.find(qkey(j,k));if(a!=over.end())return a->second;auto b=defaults.find(j);return b==defaults.end()?Rate{}:b->second;}
};
struct Input{
 std::string s;U K,N;std::vector<Rate> hazard;std::vector<std::pair<U,U>> frames;
 explicit Input(std::string z):s(std::move(z)){if(s.size()<20||s.compare(0,4,"RQT1"))throw std::runtime_error("actual RQT1");K=get64(s.data()+4);N=get64(s.data()+12);if(!K||K>65536||N>(s.size()-20)/37||s.size()!=20+37*N)throw std::runtime_error("actual RQT1 complete extent");}
 const char* at(U i)const{return s.data()+20+37*i;}
 uint16_t y(U i)const{return get16(at(i));}
 U phase(U i)const{return get16(at(i)+2);}
 bool reset(U i)const{return uint8_t(at(i)[4])&1;}
};
static mpq_class dy(U m,I e,Budget&B){
 if(!m)throw std::runtime_error("actual positive inverse old endpoint");
 mpq_class v{mpz_class(static_cast<unsigned long>(m))};
 U a=e>=0?U(e):U(-(e+1))+1;
 if(a>B.bits)throw std::runtime_error("actual exponent limb refusal");
 if(e>=0)mpq_mul_2exp(v.get_mpq_t(),v.get_mpq_t(),a);else mpq_div_2exp(v.get_mpq_t(),v.get_mpq_t(),a);
 B.q(v);return v;
}
static std::pair<mpq_class,mpq_class> inv(const Input&T,U i,Budget&B){
 const char*p=T.at(i);Rate h=T.hazard[T.phase(i)];mpq_class a,b;
 if(T.y(i)==256){a=mpq_class(mpz_class(h.q),mpz_class(h.p));a.canonicalize();b=a;}
 else{
  a=dy(get64(p+5),geti64(p+21),B);b=dy(get64(p+13),geti64(p+29),B);
  mpq_class z(mpz_class(h.q),mpz_class(h.q-h.p));z.canonicalize();a*=z;b*=z;
 }
 if(a<1)a=1;if(a>b)throw std::runtime_error("actual inverse old ordering");
 B.q(a);B.q(b);return {a,b};
}
struct Grid{mpz_class lo=0,hi=0;void add(const Grid&x){lo+=x.lo;hi+=x.hi;}};
static mpz_class rounded(const mpq_class&v,const mpz_class&S,bool upper,Budget&B){
 mpq_class w=v*S;B.q(w);mpz_class z;
 if(upper)mpz_cdiv_q(z.get_mpz_t(),mpq_numref(w.get_mpq_t()),mpq_denref(w.get_mpq_t()));
 else mpz_fdiv_q(z.get_mpz_t(),mpq_numref(w.get_mpq_t()),mpq_denref(w.get_mpq_t()));
 B.z(z);return z;
}
struct Mark{U event,q;Grid A,C;};
static Mark mark(U i,U id,Rate r,U n,U h,const Input&T,const mpz_class&S,Budget&B){
 auto V=inv(T,i,B);mpz_class P(r.p),Q(r.q),N(n),H(h);mpz_class J=Q*(N+1)-P*N;
 auto coeff=[&](const mpq_class&v)->std::pair<mpq_class,mpq_class>{
  mpq_class z=J+P*H*v;mpq_class a=P*v/z;mpq_class c=P*(1+H*v)/((N+1)*z);B.q(a);B.q(c);return {a,c};
 };
 auto a=coeff(V.first),b=coeff(V.second);
 if(a.first>b.first||a.second>b.second)throw std::runtime_error("actual monotone donor coefficient");
 return {i,id,{rounded(a.first,S,false,B),rounded(b.first,S,true,B)},{rounded(a.second,S,false,B),rounded(b.second,S,true,B)}};
}
static std::string rawkey(const Input&T,U i,U d){std::string k;k.reserve(size_t(2*d));for(U j=i-d;j<i;j++)put16(k,T.y(j));return k;}
struct Row{U n=0;std::unordered_map<uint16_t,U> h;};
struct Query{U phase;std::string key;Rate rate;std::unordered_map<std::string,U> cache;};
struct Future{
 Grid mass;std::array<Grid,257> hit;U n=0;std::array<U,257> counts{};
 void add(uint16_t y,const Mark&M,Budget&B){mass.add(M.C);hit[y].add(M.A);n=addU(n,1);counts[y]=addU(counts[y],1);B.z(mass.lo);B.z(mass.hi);B.z(hit[y].lo);B.z(hit[y].hi);}
 void clear(){mass=Grid{};for(auto&x:hit)x=Grid{};n=0;counts.fill(0);}
};
static unsigned root(std::array<unsigned,257>&P,unsigned x){while(P[x]!=x){P[x]=P[P[x]];x=P[x];}return x;}
static std::string unifier(const std::string&a,const std::string&b,Budget&B){
 if(a.size()!=b.size()||a.size()%2)throw std::runtime_error("actual same-depth source addresses");
 B.tick(514);std::array<unsigned,257>P;for(unsigned i=0;i<257;i++)P[i]=i;
 for(size_t i=0;i<a.size();i+=2){B.tick();unsigned x=root(P,get16(a.data()+i)),y=root(P,get16(b.data()+i));if(x!=y)P[std::max(x,y)]=std::min(x,y);}
 std::string k;for(unsigned i=0;i<257;i++){unsigned x=root(P,i);if(x!=i){put16(k,i);put16(k,x);}}return k;
}
struct Group{std::string code;Grid d;U mass=0,hits=0;};
static void addgroup(Group&G,const Future&F,uint16_t y,Budget&B){
 G.d.lo+=F.hit[y].lo-F.mass.hi;G.d.hi+=F.hit[y].hi-F.mass.lo;G.mass=addU(G.mass,F.n);G.hits=addU(G.hits,F.counts[y]);B.z(G.d.lo);B.z(G.d.hi);
}
static void plusgroup(Group&G,const Group&H,Budget&B){
 G.d.add(H.d);G.mass=addU(G.mass,H.mass);G.hits=addU(G.hits,H.hits);B.z(G.d.lo);B.z(G.d.hi);
}
static std::array<unsigned,257> mapping(const std::string&q){std::array<unsigned,257>P;for(unsigned j=0;j<257;j++)P[j]=j;for(size_t j=0;j<q.size();j+=4)P[get16(q.data()+j)]=get16(q.data()+j+2);return P;}
static bool contains(const std::array<unsigned,257>&P,const std::string&u,Budget&B){for(size_t j=0;j<u.size();j+=4){B.tick();if(P[get16(u.data()+j)]!=P[get16(u.data()+j+2)])return false;}return true;}
static U cappedmul(U a,U b,U cap){if(a&&b>cap/a)return cap;return std::min(cap,a*b);}
static U bell(unsigned n,U cap){
 std::vector<U>A(n+1,0),B(n+1,0);A[0]=1;
 for(unsigned i=1;i<=n;i++){std::fill(B.begin(),B.end(),0);for(unsigned j=1;j<=i;j++){U a=cappedmul(A[j],j,cap),b=A[j-1];B[j]=b>cap-a?cap:a+b;}A.swap(B);}
 U z=0;for(U x:A)z=x>cap-z?cap:z+x;return z;
}
static std::vector<std::vector<unsigned>> components(const std::string&code){
 auto P=mapping(code);std::map<unsigned,std::vector<unsigned>>D;
 for(unsigned j=0;j<257;j++)if(P[j]!=j)D[P[j]].push_back(j);
 std::vector<std::vector<unsigned>>O;for(auto&x:D){x.second.insert(x.second.begin(),x.first);O.push_back(std::move(x.second));}return O;
}
static Group aggregate(const Group&Q,const std::vector<Group>&G,const std::unordered_map<std::string,U>&ids,const std::vector<std::vector<U>>&ranks,Budget&B,U&enumerated,U&scanned){
 Group out{Q.code};size_t r=Q.code.size()/4;U scan=0;
 for(size_t j=1;j<=r&&j<ranks.size();j++)scan=addU(scan,mulU(ranks[j].size(),1+j));
 B.tick(257);auto C=components(Q.code);U upto=scan==std::numeric_limits<U>::max()?scan:scan+1;U count=1;
 for(const auto&c:C){B.tick(U(c.size())*(c.size()+1)/2);count=cappedmul(count,bell(unsigned(c.size()),upto),upto);}
 U ework=cappedmul(count,1+r,upto);
 if(ework<=scan){
  enumerated++;std::vector<std::pair<unsigned,unsigned>>rows;
  std::function<void(size_t)> all;
  all=[&](size_t j){
   B.tick();
   if(j==C.size()){
    if(rows.empty())return;
    auto V=rows;std::sort(V.begin(),V.end());std::string k;
    for(auto x:V){B.tick();put16(k,x.first);put16(k,x.second);}
    auto f=ids.find(k);if(f!=ids.end())plusgroup(out,G[f->second],B);
    return;
   }
   const auto&U=C[j];std::vector<unsigned>reps;
   std::function<void(size_t)> sub=[&](size_t i){
    B.tick();if(i==U.size()){all(j+1);return;}
    unsigned x=U[i];size_t n=reps.size();for(size_t z=0;z<n;z++){unsigned p=reps[z];rows.emplace_back(x,p);sub(i+1);rows.pop_back();}
    reps.push_back(x);sub(i+1);reps.pop_back();
   };sub(0);
  };all(0);
 }else{
  scanned++;B.tick(257);auto P=mapping(Q.code);
  for(size_t j=1;j<=r&&j<ranks.size();j++)for(U f:ranks[j]){B.tick();if(contains(P,G[f].code,B))plusgroup(out,G[f],B);}
 }
 return out;
}
static void record(std::ofstream&O,const Group&G){
 O<<"{\"map\":[";bool first=true;for(size_t j=0;j<G.code.size();j+=4){if(!first)O<<",";first=false;O<<"["<<get16(G.code.data()+j)<<","<<get16(G.code.data()+j+2)<<"]";}
 O<<"],\"derivative_lo\":\""<<G.d.lo<<"\",\"derivative_hi\":\""<<G.d.hi<<"\",\"mass_pairs\":"<<G.mass<<",\"hit_pairs\":"<<G.hits<<"}\n";
}
int main(int argc,char**argv){try{
 // raw.rqt1 gate.jlg1 output.jsonl maxwork maxrecords maxbits seconds h-num h-den...
 if(argc<10)throw std::runtime_error("actual source driver arguments");
 Budget B(parseu(argv[4]),parseu(argv[5]),parseu(argv[6]),std::stod(argv[7]));Input T(file(argv[1]));
 if(T.K>U((std::numeric_limits<int>::max()-8)/2)||argc!=8+2*int(T.K))throw std::runtime_error("actual hazard count");
 for(U j=0;j<T.K;j++){Rate h{parseu(argv[8+2*j]),parseu(argv[9+2*j])};if(!h.p||h.p>=h.q)throw std::runtime_error("actual proper hazard");T.hazard.push_back(h);}
 Gates G(file(argv[2]),T.K,B);B.keep(T.N);U begin=0;mpz_class cap=0;
 for(U i=0;i<T.N;i++){
  B.tick();if(T.y(i)>256||T.phase(i)>=T.K)throw std::runtime_error("actual RQT1 symbol/phase");
  if(T.reset(i)&&i>begin){T.frames.emplace_back(begin,i);mpz_class n(i-begin);cap+=n*(n-1)/2;begin=i;}
 }
 if(T.N){T.frames.emplace_back(begin,T.N);mpz_class n(T.N-begin);cap+=n*(n-1)/2;}
 B.z(cap);mpz_class s=3*cap+1;U bits=mpz_sizeinbase(s.get_mpz_t(),2);if(bits>B.bits)throw std::runtime_error("actual source count resolution limb refusal");mpz_class S=1;S<<=bits;B.z(S);
 std::vector<Mark>M;std::vector<Query>Q;std::unordered_map<std::string,U>qi;std::vector<U>phase_reads(T.K,0);
 U supported=0,hits=0,peakrows=0;
 for(auto F:T.frames){
  std::unordered_map<std::string,Row>C;
  for(U i=F.first;i<F.second;i++){
   B.tick();U d=std::min<U>(G.D,i-F.first),actual=d;Row*r=nullptr;std::string k;
   for(;;){B.tick(1+actual);k=rawkey(T,i,actual);auto q=C.find(k);if(q!=C.end()){r=&q->second;break;}if(!actual)break;actual--;}
   if(r){supported++;auto a=r->h.find(T.y(i));U h=a==r->h.end()?0:a->second;hits+=bool(h);Rate p=G.rate(T.phase(i),k);
    if(p.p){std::string q=qkey(T.phase(i),k);auto f=qi.find(q);U id;
     if(f==qi.end()){B.keep(2+257);id=Q.size();qi.emplace(q,id);Q.push_back({T.phase(i),k,p,{}});}
     else id=f->second;
     B.keep(5);M.push_back(mark(i,id,p,r->n,h,T,S,B));phase_reads[T.phase(i)]++;
    }
   }
   for(U j=0;j<=d;j++){B.tick(1+j);Row&x=C[rawkey(T,i,j)];x.n=addU(x.n,1);U&h=x.h[T.y(i)];h=addU(h,1);}
   peakrows=std::max<U>(peakrows,C.size());
  }
 }
 std::vector<Future>F(Q.size());std::vector<U>active;std::vector<Group>groups;std::unordered_map<std::string,U>ids;size_t m=M.size();U pairs=0;
 for(size_t z=T.frames.size();z-->0;){auto ep=T.frames[z];active.clear();
  for(U q=ep.second;q-->ep.first;){
   B.tick();uint16_t y=T.y(q);U avail=std::min<U>(G.D,q-ep.first);
   // All actual writes at event q donate only to strictly later reads.
   for(U j:active){B.tick();Query&x=Q[j];U d=x.key.size()/2;if(d>avail)continue;B.tick(d);std::string k=rawkey(T,q,d);if(k==x.key)continue;
    auto f=x.cache.find(k);U id;
    if(f==x.cache.end()){B.keep(1);pairs++;std::string u=unifier(x.key,k,B);if(u.empty())throw std::runtime_error("distinct raw addresses must need a merge");auto g=ids.find(u);
     if(g==ids.end()){B.keep(4+u.size()/4);id=groups.size();ids.emplace(u,id);groups.push_back(Group{u});}
     else id=g->second;
     x.cache.emplace(std::move(k),id);
    }else id=f->second;
    addgroup(groups[id],F[j],y,B);
   }
   if(m&&M[m-1].event==q){const Mark&v=M[--m];if(!F[v.q].n)active.push_back(v.q);F[v.q].add(y,v,B);}
  }
  for(U j:active){B.tick(257);F[j].clear();}
 }
 if(m)throw std::runtime_error("actual reverse mark extent");
 mpz_class actual_mass=0;std::vector<std::vector<U>>ranks(258);
 for(U i=0;i<groups.size();i++){auto&q=groups[i];size_t r=q.code.size()/4;if(!r||r>=ranks.size()||q.d.lo>q.d.hi||q.hits>q.mass)throw std::runtime_error("actual quotient residual group invariant");actual_mass+=q.mass;ranks[r].push_back(i);}
 if(actual_mass>cap)throw std::runtime_error("actual pair exposure cap");
 std::ofstream O(argv[3]);if(!O)throw std::runtime_error("actual output open");O<<"{\"format\":\"RQR1\",\"grid_bits\":"<<bits<<",\"events\":"<<T.N<<",\"marks\":"<<M.size()<<",\"complete\":false}\n";
 U candidates=0,positive=0,open=0,enumerated=0,scanned=0;mpz_class bestlo=0,besthi=0;
 // Actual witness-born menu only: a minimal quotient group has a
 // target-compatible source pair. All contained groups, incl misses,
 // contribute to its tied residual. This is not all partitions.
 for(const auto&g:groups){B.tick();if(!g.hits)continue;candidates++;Group x=aggregate(g,groups,ids,ranks,B,enumerated,scanned);bestlo=std::max(bestlo,x.d.lo);besthi=std::max(besthi,x.d.hi);
  if(x.d.hi>0){open++;positive+=x.d.lo>0;record(O,x);}
 }
 O<<"{\"complete\":true,\"groups\":"<<groups.size()<<",\"pairs\":"<<pairs<<",\"witness_candidates\":"<<candidates<<",\"positive_lower\":"<<positive<<",\"open_upper\":"<<open<<",\"best_lo\":\""<<bestlo<<"\",\"best_hi\":\""<<besthi<<"\"}\n";if(!O)throw std::runtime_error("actual output write");
 struct rusage rss{};getrusage(RUSAGE_SELF,&rss);
 std::cout<<"{\"complete\":true,\"events\":"<<T.N<<",\"frames\":"<<T.frames.size()<<",\"supported\":"<<supported<<",\"hits\":"<<hits<<",\"paid_read_events\":"<<M.size()<<",\"paid_query_cells\":"<<Q.size()<<",\"groups\":"<<groups.size()<<",\"pair_keys\":"<<pairs<<",\"actual_mass_pairs\":\""<<actual_mass<<"\",\"grid_bits\":"<<bits<<",\"candidate_witnesses\":"<<candidates<<",\"positive_lower\":"<<positive<<",\"open_upper\":"<<open<<",\"refinement_route\":"<<enumerated<<",\"scan_route\":"<<scanned<<",\"peak_local_rows\":"<<peakrows<<",\"named_work\":"<<B.work<<",\"named_records\":"<<B.records<<",\"phase_paid_reads\":[";
 for(size_t j=0;j<phase_reads.size();j++){if(j)std::cout<<",";std::cout<<phase_reads[j];}
 std::cout<<"],\"seconds\":"<<std::chrono::duration<double>(Clock::now()-B.start).count()<<",\"RSS_KiB\":"<<rss.ru_maxrss<<"}\n";
 return 0;
}catch(const std::exception&e){std::cerr<<"incomplete source: "<<e.what()<<std::endl;return 1;}}

