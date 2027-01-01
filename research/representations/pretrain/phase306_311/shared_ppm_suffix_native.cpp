// Native independently replayed shared suffix counts, no old grammar or
// target probability evaluation. Exact no-drop/no-wrap route only.
// General signed-difference online fallback is shared_ppm_suffix.py.
#include "native_positive_prefix.cpp"
#include <map>
#include <string>
namespace ss {
using np::U;using np::I;using np::X;using np::E;
using Clock=std::chrono::steady_clock;
struct Pair {U h,n;};
struct Stats {U fields,bytes,events,rows,cells,named,peak,visits,complete,poison;};
static_assert(sizeof(Pair)==16&&sizeof(Stats)==80,"shared suffix ABI");
struct Row {std::map<uint16_t,I> d; I sum=0;};
class Counter {
 public:
 std::vector<uint32_t>D;std::map<std::string,Row>R;
 U cap,work,visits=0,named=0,peak=0,cells=0,fields=0,bytes=0,events=0;bool poison=false;
 Counter(const uint32_t*d,U k,U c,U w):cap(c),work(w){
   np::need(d&&k&&k<=SIZE_MAX/sizeof(uint32_t));D.assign(d,d+k);
   np::need(std::is_sorted(D.begin(),D.end())&&std::adjacent_find(D.begin(),D.end())==D.end());
   named=4*D.capacity();if(named>cap)throw std::length_error("selected suffix bank");peak=named;
 }
 void charge(U n){if(n>work-visits)throw std::length_error("suffix named visits");visits+=n;}
 void check(X n){if(n>cap)throw std::length_error("suffix named payload");peak=std::max(peak,U(n));}
 std::string key(np::PPM&P,uint32_t d){charge(1+d);return d?std::string(reinterpret_cast<const char*>(P.h.data()+P.h.size()-d),d):std::string();}
 void add(const std::string&k,uint16_t y,I v){
   charge(1);auto i=R.find(k);auto j=i==R.end()?std::map<uint16_t,I>::iterator():i->second.d.find(y);
   bool fresh=i==R.end(),newcell=fresh||j==i->second.d.end();
   check(X(named)+(fresh?16+k.size():0)+(newcell?16:0)+k.size());
   if(fresh){i=R.emplace(k,Row{}).first;named+=16+k.size();}
   if(newcell){j=i->second.d.emplace(y,0).first;named+=16;++cells;}
   E z=E(j->second)+v,s=E(i->second.sum)+v;
   np::need(z>=INT64_MIN&&z<=INT64_MAX&&s>=INT64_MIN&&s<=INT64_MAX);
   j->second=I(z);i->second.sum=I(s);
   if(!j->second){i->second.d.erase(j);named-=16;--cells;}
   if(i->second.d.empty()){np::need(!i->second.sum);named-=16+k.size();R.erase(i);}
 }
 Pair target(np::PPM&P,const std::vector<uint32_t>&path,const std::string&k,uint32_t d,uint16_t y){
   U a=0,b=0;if(d<path.size()){
      auto p=path[d];a=P.r[p].total;
      if(y<256)for(uint32_t j=P.r[p].count;j;j=P.r[j].edge){charge(1);auto q=P.r[j];if(q.total==y){b=q.count;break;}}
   }
   auto i=R.find(k);E h=b,n=a;
   if(i!=R.end()){auto q=i->second.d.find(y);if(q!=i->second.d.end())h+=q->second;n+=i->second.sum;}
   np::need(h>=0&&h<=n&&n<=UINT64_MAX);return {U(h),U(n)};
 }
 void field(np::PPM&P,const uint8_t*w,U N,Pair*out,U count,double sec){
   np::need(!poison&&std::isfinite(sec)&&sec>0&&(N==0||w)&&out&&D.back()<=P.depth&&bytes==P.n&&!P.dropped);
   if(X(P.n)+N>=UINT32_MAX)throw std::length_error("no-wrap route");
   X extent=(X(N)+1)*D.size();np::need(extent==count&&extent<=SIZE_MAX/sizeof(Pair));
   // Caller owns all output capacity, old PPM old-state/scratch;
   // this cap covers named correction payload + path/key temporaries.
   check(X(named)+4*(X(P.depth)+1)+D.back());
   auto start=Clock::now();auto expired=[&](){return std::chrono::duration<double>(Clock::now()-start).count()>=sec;};
   try{
     for(U k=0;k<=N;++k){
       if(expired())throw std::length_error("suffix deadline");
       uint16_t y=k<N?w[k]:256;
       auto p=P.path();check(X(named)+4*p.capacity()+D.back());
       for(size_t j=0;j<D.size();++j){uint32_t d=D[j];charge(1);
         if(k<d){out[k*D.size()+j]={0,0};continue;}
         auto a=key(P,d);out[k*D.size()+j]=target(P,p,a,d,y);
       }
       // Release path before old transactional journal and edits.
       std::vector<uint32_t>().swap(p);
       if(y==256){
         for(auto d:D)if(k>=d)add(key(P,d),256,1);
       }else{
         for(auto d:D)if(k<d&&d<=P.h.size())add(key(P,d),y,-1);
         P.observe(uint8_t(y));
         if(P.dropped)throw std::length_error("no-drop route refused; use general signed fallback");
         ++bytes;
       }
       ++events;
     }
     if(expired())throw std::length_error("suffix deadline at completed field");
     ++fields;
   }catch(...){poison=true;throw;}
 }
 Stats info()const{return {fields,bytes,events,R.size(),cells,named,peak,visits,U(!poison),U(poison)};}
};
}
extern "C"{
void* ss_open(const uint32_t*d,uint64_t k,uint64_t c,uint64_t w,int*err)noexcept{
 try{auto*p=new ss::Counter(d,k,c,w);if(err)*err=0;return p;}catch(...){if(err)*err=np::code();return nullptr;}
}
void ss_close(void*p)noexcept{delete static_cast<ss::Counter*>(p);}
int ss_info(void*p,ss::Stats*s)noexcept{if(!p||!s)return 1;*s=static_cast<ss::Counter*>(p)->info();return 0;}
int ss_field(void*p,void*old,const uint8_t*w,uint64_t n,ss::Pair*out,uint64_t count,double sec)noexcept{
 try{np::need(p&&old);static_cast<ss::Counter*>(p)->field(*static_cast<np::PPM*>(old),w,n,out,count,sec);return 0;}catch(...){return np::code();}
}
}
