// Actual pure same-depth symbol quotient replay of JLG1 local cache.
// Source owner raw RQT1 and canonical map only. Same exact causal
// writes (all prior suffixes), reset, longest MAPPED supported route.
// Emit BOTH gate-address controls:
//   raw_selector LGT1: RAW suffix at selected MAPPED depth (actual
//      RPM/JLG physical raw gate lookup; not the old selected depth)
//   mapped_selector LGT1: projected suffix at that same depth
// Same proper per-read cache ratio (1+C/B)/(N+1). Existing Phase415
// fitter learns/charges actual gate rows for either address contract.
// Whole-field outer donor unchanged only on zero-rate owner phases.
#define main old_cic_main
#include "causal_interval_copy.cpp"
#undef main
#include <sys/resource.h>
#include <unordered_map>
#include <array>
#include <limits>
#include <cmath>
struct MGRow {U n=0;std::unordered_map<uint16_t,U> c;};
static uint16_t mg16(const char*p){return uint16_t(uint8_t(p[0]))|(uint16_t(uint8_t(p[1]))<<8);}
static I mgi64(const char*p){U x=u64(p);I z;std::memcpy(&z,&x,8);return z;}
static void mgout64(std::ofstream&o,U x){for(int i=0;i<8;i++)o.put(char(x>>(8*i)));}
static U mgadd(U a,U b){if(b>std::numeric_limits<U>::max()-a)throw std::runtime_error("actual mapped count/work overflow");return a+b;}
static U mgu(const char*s){std::string q(s);size_t j=0;if(q.empty()||q[0]=='-')throw std::runtime_error("actual unsigned input");U z=std::stoull(q,&j);if(j!=q.size())throw std::runtime_error("actual integer input");return z;}
struct MGBudget {
 U work=0,limit,records=0,record_limit;Clock::time_point start,deadline;
 MGBudget(U w,U r,double seconds):limit(w),record_limit(r),start(Clock::now()){if(!(seconds>0)||!std::isfinite(seconds))throw std::runtime_error("actual wall bound");deadline=start+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));}
 void tick(U n=1){work=mgadd(work,n);if(work>limit||Clock::now()>deadline)throw std::runtime_error("actual mapped source work/time refusal");}
 void add(U n=1){records=mgadd(records,n);if(records>record_limit)throw std::runtime_error("actual mapped local named record refusal");}
};
static std::array<uint16_t,257> mgmap(const std::string&s){
 if(s.size()<12||s.compare(0,4,"RSM1"))throw std::runtime_error("actual canonical raw symbol merge RSM1");
 U n=u64(s.data()+4);if(n>(s.size()-12)/4||s.size()!=12+4*n)throw std::runtime_error("actual map extent");
 std::array<uint16_t,257>P;for(unsigned y=0;y<257;y++)P[y]=uint16_t(y);
 int last=-1;
 for(U j=0;j<n;j++){unsigned x=mg16(s.data()+12+4*j),y=mg16(s.data()+14+4*j);if(x>256||y>=x||int(x)<=last)throw std::runtime_error("actual canonical min-representative map");P[x]=uint16_t(y);last=x;}
 for(unsigned x=0;x<257;x++)if(P[P[x]]!=P[x])throw std::runtime_error("actual idempotent symbol quotient");
 return P;
}
static void mgput16(std::string&k,uint16_t y){k.push_back(char(y&255));k.push_back(char(y>>8));}
static std::string mgkey(const std::vector<uint16_t>&v,U d,const std::array<uint16_t,257>*P){
 std::string k;k.reserve(size_t(2*d));for(U i=v.size()-d;i<v.size();i++)mgput16(k,P?(*P)[v[i]]:v[i]);return k;
}
static void mgrow(std::ofstream&o,U phase,const std::string&k,const MGRow&row,R z){
 if(k.size()>255||phase>65535)throw std::runtime_error("actual LGT1 key/phase ABI");
 o.put(char(phase&255));o.put(char(phase>>8));o.put(char(k.size()));o.write(k.data(),k.size());mgout64(o,row.n);mgout64(o,row.c.size());mgout64(o,z.lo.m);mgout64(o,U(z.lo.e));mgout64(o,z.hi.m);mgout64(o,U(z.hi.e));
}
int main(int argc,char**argv){try{
 // raw.rqt1 D map.rsm1 raw_selector.lgt1 mapped_selector.lgt1
 // maxwork max_live_records seconds h-num h-den ...
 if(argc<11)throw std::runtime_error("actual mapped gate tape arguments");
 MGBudget B(mgu(argv[6]),mgu(argv[7]),std::stod(argv[8]));
 std::string raw=read(argv[1]);U D=mgu(argv[2]);if(D>127||raw.size()<20||raw.compare(0,4,"RQT1"))throw std::runtime_error("actual RQT1/LGT1 depth ABI");
 U K=u64(raw.data()+4),N=u64(raw.data()+12);
 if(!K||K>65536||K>U((std::numeric_limits<int>::max()-9)/2)||argc!=9+2*int(K)||N>(raw.size()-20)/37||raw.size()!=20+37*N)throw std::runtime_error("actual source extent/hazards");
 auto P=mgmap(read(argv[3]));std::vector<U>a(K),b(K);for(U j=0;j<K;j++){a[j]=mgu(argv[9+2*j]);b[j]=mgu(argv[10+2*j]);if(!a[j]||a[j]>=b[j])throw std::runtime_error("actual proper hazard");}
 std::ofstream O(argv[4],std::ios::binary),Q(argv[5],std::ios::binary);
 if(!O||!Q)throw std::runtime_error("actual mapped tape output open");O.write("LGT1",4);Q.write("LGT1",4);mgout64(O,N);mgout64(Q,N);
 std::unordered_map<std::string,MGRow> M,R0;std::vector<uint16_t>hist;
 std::vector<U>old_depth(D+1),new_depth(D+1);U old_active=0,new_active=0,old_hits=0,new_hits=0,shifts=0,changed=0,peakrows=0,peakrecords=0,fields=0;
 for(U t=0;t<N;t++){
  B.tick();const char*p=raw.data()+20+37*t;uint16_t y=mg16(p),j=mg16(p+2);uint8_t flag=uint8_t(p[4]);if(j>=K||y>256)throw std::runtime_error("actual raw event");
  if(flag&1){M.clear();R0.clear();hist.clear();B.records=0;}
  U d=std::min<U>(D,hist.size());std::vector<std::string>A(d+1),C(d+1);
  for(U l=0;l<=d;l++){B.tick(1+2*l);A[l]=mgkey(hist,l,nullptr);C[l]=mgkey(hist,l,&P);}
  MGRow*old=nullptr,*now=nullptr;U od=d,nd=d;
  for(;;){B.tick();auto z=R0.find(A[od]);if(z!=R0.end()){old=&z->second;break;}if(!od)break;od--;}
  for(;;){B.tick();auto z=M.find(C[nd]);if(z!=M.end()){now=&z->second;break;}if(!nd)break;nd--;}
  auto hit=[&](const MGRow*r)->U{if(!r)return 0;auto z=r->c.find(y);return z==r->c.end()?0:z->second;};
  U H0=hit(old),H1=hit(now);
  if(old){old_active++;old_hits+=bool(H0);old_depth[od]++;if(!now||nd<od)throw std::runtime_error("same-priority raw merge must retain all old support");}
  if(now){
   new_active++;new_hits+=bool(H1);new_depth[nd]++;shifts+=(!old||nd!=od);changed+=(!old||nd!=od||now->n!=old->n||H1!=H0);
   R inv;if(y==256)inv=rat(one(),b[j],a[j]);else {inv={{u64(p+5),mgi64(p+21)},{u64(p+13),mgi64(p+29)}};inv=rat(inv,b[j],b[j]-a[j]);}
   R z=rat(plus(one(),rat(inv,H1,1)),1,mgadd(1,now->n));mgrow(O,j,A[nd],*now,z);mgrow(Q,j,C[nd],*now,z);
  }
  // All actual prior raw suffix offers committed after y; same
  // depth in map, therefore one write per projected depth/event.
  auto write=[&](auto&bank,const std::string&key){
   B.tick();auto it=bank.find(key);
   if(it==bank.end()){B.add(1);it=bank.emplace(key,MGRow{}).first;}
   auto&z=it->second;auto f=z.c.find(y);if(f==z.c.end()){B.add(1);f=z.c.emplace(y,0).first;}f->second=mgadd(f->second,1);z.n=mgadd(z.n,1);
  };
  for(U l=0;l<=d;l++){write(R0,A[l]);write(M,C[l]);}
  peakrows=std::max<U>(peakrows,M.size()+R0.size());peakrecords=std::max(peakrecords,B.records);
  if(D){hist.push_back(y);if(hist.size()>D)hist.erase(hist.begin());}
  fields+=y==256;
 }
 if(!O||!Q)throw std::runtime_error("actual mapped gate tape write");
 struct rusage r{};getrusage(RUSAGE_SELF,&r);
 std::cout<<"{\"complete\":true,\"events\":"<<N<<",\"fields\":"<<fields<<",\"old_active\":"<<old_active<<",\"new_active\":"<<new_active<<",\"old_hits\":"<<old_hits<<",\"new_hits\":"<<new_hits<<",\"route_shifts\":"<<shifts<<",\"exposure_changes\":"<<changed<<",\"peak_both_rows\":"<<peakrows<<",\"peak_named_rows_counts\":"<<peakrecords<<",\"named_work\":"<<B.work<<",\"old_depth\":[";
 for(U d=0;d<=D;d++){if(d)std::cout<<",";std::cout<<old_depth[d];}std::cout<<"],\"new_depth\":[";for(U d=0;d<=D;d++){if(d)std::cout<<",";std::cout<<new_depth[d];}
 std::cout<<"],\"seconds\":"<<std::chrono::duration<double>(Clock::now()-B.start).count()<<",\"RSS_KiB\":"<<r.ru_maxrss<<"}\n";return 0;
}catch(const std::exception&e){std::cerr<<"incomplete mapped source: "<<e.what()<<std::endl;return 1;}}

