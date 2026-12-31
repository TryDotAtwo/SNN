// One-call matched native teacher prefill/MAP or free generation.
// Same positive score accumulator, framing, and resource accounting.
#include "ncl_online.cpp"
namespace ncl_online {
struct ReplayStats{
 R product=one();
 U requested=0,bytes=0,product_bytes=0,docs=0,attempted=0,resolved=0,correct=0,mode=0,reason=0,route=0,named=0,base_named=0;
 double seconds=0,map_seconds=0,observe_seconds=0,product_seconds=0;
};
static_assert(sizeof(ReplayStats)==160);
struct Restore{Base&x;U old;Restore(Base&a,U cap):x(a),old(a.memory){x.memory=cap;}~Restore(){x.memory=old;}};
struct NCLCalls{
 Base&x;explicit NCLCalls(Base&a):x(a){}
 void reset(){x.reset();}
 int map(){return x.map();}
 unsigned sample(){return x.sample();}
 R observe(unsigned c){return x.observe(c);}
 void check(){x.check();}
};
struct FNGCalls{
 frozen_context::Session&s;U cap,bits;Clock::time_point start;double seconds;
 FNGCalls(frozen_context::Session&a,U c,U b,double q):s(a),cap(c),bits(b),start(Clock::now()),seconds(q){}
 void reset(){s.state=0;}
 void check(){frozen_context::timecheck(start,seconds);}
 int map(){return s.M->map(s.M->N[s.state].emit,bits,std::max(0.,seconds-elapsed(start)),cap,s.st);}
 unsigned sample(){return s.M->sample(s.M->N[s.state].emit,s.rng);}
 R observe(unsigned c){R p=s.M->probability(s.M->N[s.state].emit,c,s.st);UI n=s.M->step(s.state,c,s.st);s.state=n;++s.st.bytes;return p;}
};
static W framing(const uint8_t*raw,U n,const U*off,U nd){
 if(n&&!raw||!off||!nd||off[0]||off[nd]!=n)throw std::invalid_argument("replay framing");
 for(U j=0;j<nd;j++)if(off[j]>off[j+1])throw std::invalid_argument("replay document offsets");
 return W(n)+W(nd+1)*sizeof(U)+sizeof(ReplayStats);
}
template<class Q>static void addbyte(Q&x,unsigned c,ReplayStats&s,uint8_t*out=nullptr){
 auto t=Clock::now();R p=x.observe(c);s.observe_seconds+=elapsed(t);
 if(out)out[s.bytes]=uint8_t(c);++s.bytes;t=Clock::now();s.product=kt(s.product,p);++s.product_bytes;s.product_seconds+=elapsed(t);
}
template<class Q>static ReplayStats replay(Q&x,const uint8_t*raw,U n,const U*off,U nd,int greedy,U route,U named,U base){
 auto start=Clock::now();ReplayStats s;s.requested=n;s.mode=greedy?1:0;s.route=route;s.named=named;s.base_named=base;
 try{
  for(U j=0;j<nd;j++){
   x.check();x.reset();
   for(U i=off[j];i<off[j+1];i++){
    if((i&1023)==0)x.check();unsigned c=raw[i];
    if(greedy){auto t=Clock::now();++s.attempted;int b=x.map();s.map_seconds+=elapsed(t);if(b>=0){++s.resolved;s.correct+=unsigned(b)==c;}}
    addbyte(x,c,s);
   }++s.docs;
  }
 }catch(...){s.reason=2;}
 s.seconds=elapsed(start);return s;
}
template<class Q>static ReplayStats generate(Q&x,uint8_t*out,U n,int sample,U route,U named,U base){
 auto start=Clock::now();ReplayStats s;s.requested=n;s.mode=sample?3:2;s.route=route;s.named=named;s.base_named=base;
 try{
  for(U i=0;i<n;i++){
   x.check();auto t=Clock::now();int c=-1;++s.attempted;
   if(sample)c=x.sample();else c=x.map();s.map_seconds+=elapsed(t);
   if(c<0){s.reason=1;break;}if(c>=256)throw std::logic_error("generation byte");++s.resolved;addbyte(x,unsigned(c),s,out);
  }
 }catch(...){s.reason=2;}
 s.seconds=elapsed(start);return s;
}
extern "C" int ncl_online_replay(void*p,const void*raw,U n,const U*off,U nd,int greedy,double seconds,ReplayStats*out)noexcept{
 try{if(!p||!out||greedy<0||greedy>1)return 2;auto&x=*static_cast<Base*>(p);W ext=framing(static_cast<const uint8_t*>(raw),n,off,nd);
  if(x.m.named()+x.named()+ext>=x.memory)throw std::length_error("matched NCL replay cap");
  Restore cap(x,U(W(x.memory)-ext));x.begin(seconds);NCLCalls c(x);*out=replay(c,static_cast<const uint8_t*>(raw),n,off,nd,greedy,x.st.route,checked(x.named()+ext),x.m.named());return 0;
 }catch(...){return 2;}
}
extern "C" int ncl_fng_replay(void*p,const void*raw,U n,const U*off,U nd,int greedy,U bits,double seconds,ReplayStats*out)noexcept{
 try{if(!p||!out||!bits||greedy<0||greedy>1)return 2;auto&s=*static_cast<frozen_context::Session*>(p);auto&m=*s.M;W ext=framing(static_cast<const uint8_t*>(raw),n,off,nd)+sizeof(s);
  if(m.named()+ext>=m.mem)throw std::length_error("matched FNG replay cap");
  FNGCalls c(s,U(W(m.mem)-ext),bits,seconds);*out=replay(c,static_cast<const uint8_t*>(raw),n,off,nd,greedy,2,checked(ext),m.named());return 0;
 }catch(...){return 2;}
}
extern "C" int ncl_online_generate(void*p,void*raw,U n,int sample,double seconds,ReplayStats*out)noexcept{
 try{if(!p||!out||n&&!raw||sample<0||sample>1)return 2;auto&x=*static_cast<Base*>(p);W ext=W(n)+sizeof(ReplayStats);
  if(x.m.named()+x.named()+ext>=x.memory)throw std::length_error("matched NCL generation cap");
  Restore cap(x,U(W(x.memory)-ext));x.begin(seconds);NCLCalls c(x);*out=generate(c,static_cast<uint8_t*>(raw),n,sample,x.st.route,checked(x.named()+ext),x.m.named());return 0;
 }catch(...){return 2;}
}
extern "C" int ncl_fng_generate(void*p,void*raw,U n,int sample,U bits,double seconds,ReplayStats*out)noexcept{
 try{if(!p||!out||n&&!raw||!bits||sample<0||sample>1)return 2;auto&s=*static_cast<frozen_context::Session*>(p);auto&m=*s.M;W ext=W(n)+sizeof(ReplayStats)+sizeof(s);
  if(m.named()+ext>=m.mem)throw std::length_error("matched FNG generation cap");
  FNGCalls c(s,U(W(m.mem)-ext),bits,seconds);*out=generate(c,static_cast<uint8_t*>(raw),n,sample,2,checked(ext),m.named());return 0;
 }catch(...){return 2;}
}
} // namespace ncl_online

