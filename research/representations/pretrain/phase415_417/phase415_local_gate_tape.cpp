// Training ledger of actual causal local cache gate opportunities.
// Known direct memory baseline, no semantic tokens/templates. Actual
// longest previously supported local suffix, all observed suffix writes,
// reset only at declared independent frame boundary. No heldout access.
#define main old_cic_main
#include "causal_interval_copy.cpp"
#undef main
#include <sys/resource.h>
#include <unordered_map>
struct Row {U n=0;std::unordered_map<uint16_t,U> c;};
static uint16_t u16(const char*p){uint16_t x;std::memcpy(&x,p,2);return x;}
static I i64(const char*p){I x;std::memcpy(&x,p,8);return x;}
static void out64(std::ofstream&o,U x){for(int i=0;i<8;i++)o.put(char(x>>(8*i)));}
static std::string key(const std::vector<uint16_t>&v,U d){std::string q;q.reserve(2*d);for(U i=v.size()-d;i<v.size();i++){q.push_back(char(v[i]&255));q.push_back(char(v[i]>>8));}return q;}
int main(int argc,char**argv){try{
 auto start=Clock::now();if(argc<6)throw std::runtime_error("tape depth output h-num h-den...");std::string raw=read(argv[1]);U D=std::stoull(argv[2]);if(raw.size()<20||raw.compare(0,4,"RQT1"))throw std::runtime_error("RQT1");U K=u64(raw.data()+4),N=u64(raw.data()+12);if(raw.size()!=20+37*N||argc!=4+2*K)throw std::runtime_error("actual tape extent/hazards");std::vector<U> a(K),b(K);for(U j=0;j<K;j++){a[j]=std::stoull(argv[4+2*j]);b[j]=std::stoull(argv[5+2*j]);if(!a[j]||a[j]>=b[j])throw std::runtime_error("hazard");}
 std::ofstream gate(argv[3],std::ios::binary);gate.write("LGT1",4);out64(gate,N);std::unordered_map<std::string,Row> M;std::vector<uint16_t>hist;R v=one();std::vector<R> F;std::vector<U> depthhit(D+1);U active=0,hits=0,fields=0,peakrows=0,peakcounts=0,counts=0,work=0;
 for(U t=0;t<N;t++){
  const char*p=raw.data()+20+37*t;uint16_t y=u16(p),j=u16(p+2);uint8_t flag=uint8_t(p[4]);if(j>=K||y>256)throw std::runtime_error("raw symbol/phase");if(flag&1){M.clear();hist.clear();counts=0;}
  R inv;if(y==256)inv=rat(one(),b[j],a[j]);else {inv={{u64(p+5),i64(p+21)},{u64(p+13),i64(p+29)}};inv=rat(inv,b[j],b[j]-a[j]);}
  U d=std::min<U>(D,hist.size());Row* row=nullptr;U actual=d;
  for(;;){auto it=M.find(key(hist,actual));work++;if(it!=M.end()&&it->second.n){row=&it->second;break;}if(!actual)break;actual--;}
  if(row){active++;depthhit[actual]++;auto it=row->c.find(y);U c=it==row->c.end()?0:it->second;hits+=bool(c);R z=rat(plus(one(),rat(inv,c,1)),1,1+row->n);v=times(v,z);auto k=key(hist,actual);gate.put(char(j&255));gate.put(char(j>>8));gate.put(char(k.size()));gate.write(k.data(),k.size());out64(gate,row->n);out64(gate,row->c.size());out64(gate,z.lo.m);out64(gate,U(z.lo.e));out64(gate,z.hi.m);out64(gate,U(z.hi.e));}
  for(U k=0;k<=d;k++){auto& z=M[key(hist,k)];auto it=z.c.find(y);if(it==z.c.end()){z.c.emplace(y,1);counts++;}else it->second++;z.n++;work++;}peakrows=std::max<U>(peakrows,M.size());peakcounts=std::max(peakcounts,counts);
  if(D){hist.push_back(y);if(hist.size()>D)hist.erase(hist.begin());}
  if(y==256){F.push_back(v);v=one();fields++;}
 }
 if(!gate)throw std::runtime_error("gate write");
 struct rusage r{};getrusage(RUSAGE_SELF,&r);std::cout<<"{\"events\":"<<N<<",\"fields\":"<<fields<<",\"active\":"<<active<<",\"hits\":"<<hits<<",\"peak_local_rows\":"<<peakrows<<",\"peak_local_counts\":"<<peakcounts<<",\"named_visits\":"<<work<<",\"depth_hits\":[";for(U k=0;k<=D;k++){if(k)std::cout<<",";std::cout<<depthhit[k];}std::cout<<"],\"seconds\":"<<elapsed(start)<<",\"RSS_KiB\":"<<r.ru_maxrss<<"}"<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
