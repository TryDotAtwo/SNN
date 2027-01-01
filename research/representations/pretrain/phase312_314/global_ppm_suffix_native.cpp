// Exact correction-free actual global PPM empirical byte-law ratios.
// Borrowed actual observed uint16 byte/STOP + R32 old inverse packet.
// No role/grammar/hash fitting, no second old law, no hidden state.
#include "native_positive_prefix.cpp"
namespace gs {
using np::U;using np::X;using np::R;
struct Column{U active,hit,miss,neutral;};
struct Stats{U events,bytes,stops,cols,visits,complete,reason;double seconds;};
static_assert(sizeof(Column)==32&&sizeof(Stats)==64,"actual global suffix ABI");
static void replay(np::PPM&P,const uint16_t*y,const R*inverse,U N,const uint32_t*D,U K,R*const*out,Column*C,U work,double seconds,Stats&st){
 np::need(y&&inverse&&D&&out&&C&&N&&K&&P.n==0&&!P.dropped&&P.used==2&&P.h.empty()&&std::isfinite(seconds)&&seconds>0);
 np::need(X(N)*sizeof(R)<=SIZE_MAX&&X(N)*sizeof(uint16_t)<=SIZE_MAX&&X(K)*sizeof(void*)<=SIZE_MAX&&X(K)*sizeof(Column)<=SIZE_MAX);
 for(U j=0;j<K;++j){np::need(out[j]&&D[j]<=P.depth&&(!j||D[j-1]<D[j]));C[j]={};}
 st.cols=K;auto start=std::chrono::steady_clock::now();
 auto charge=[&](U n){if(n>work-st.visits)throw std::length_error("actual global suffix named work");st.visits+=n;};
 auto elapsed=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
 for(U i=0;i<N;++i){
   if(elapsed()>=seconds)throw std::length_error("actual global suffix deadline");
   charge(1);uint16_t a=y[i];R z=inverse[i];np::need(a<=256&&np::valid(z)&&z.lo.m&&np::cmp(z.hi,np::one.hi)>=0);
   auto p=P.path();
   for(U j=0;j<K;++j){
     uint32_t d=D[j];charge(1);U h=0,n=0;
     if(d<p.size()){
       auto b=P.r[p[d]];
       // Exact actual count total before first possible wrap in
       // fresh source; afterwards sum all raw uint32 entries.
       bool safe=P.n<UINT32_MAX;
       if(safe)n=b.total;
       if(!safe||a<256){
         for(uint32_t k=b.count;k;k=P.r[k].edge){
           charge(1);auto q=P.r[k];if(!safe)n+=q.count;if(q.total==a){h=q.count;if(safe)break;}
         }
       }
     }
     np::need(h<=n);
     R r=n?np::rat(z,h,n):np::one;np::need(np::valid(r));
     if(n){++C[j].active;if(h)++C[j].hit;else ++C[j].miss;}
     if(np::cmp(r.lo,np::one.lo)==0&&np::cmp(r.hi,np::one.hi)==0)++C[j].neutral;
     out[j][i]=r;
   }
   // Global PPM history deliberately survives observed STOP.
   // Release path before owning old count transaction.
   std::vector<uint32_t>().swap(p);
   if(a<256){P.observe(uint8_t(a));++st.bytes;}else ++st.stops;
   ++st.events;
 }
 st.seconds=elapsed();if(st.seconds>=seconds)throw std::length_error("actual complete global suffix deadline");
 st.complete=1;
}
}
extern "C" int gs_replay(void*old,const uint16_t*y,const np::R*inverse,uint64_t N,const uint32_t*D,uint64_t K,np::R*const*out,gs::Column*C,uint64_t work,double seconds,gs::Stats*s)noexcept{
 if(!s)return 1;gs::Stats q{};auto t=std::chrono::steady_clock::now();
 try{np::need(old);gs::replay(*static_cast<np::PPM*>(old),y,inverse,N,D,K,out,C,work,seconds,q);*s=q;return 0;}
 catch(...){q.reason=np::code();q.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();*s=q;return int(q.reason);}
}
