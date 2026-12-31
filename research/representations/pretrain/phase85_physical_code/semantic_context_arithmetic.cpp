#include "semantic_context_online.cpp"
// Deterministic integer CDF from rigorous lower probabilities; one count reserve.
extern "C" int kat_cdf(void*p,U total,U*out) noexcept {
 try {
  if(!p||!out||total<=256||total>(U(1)<<62))return 1;
  auto&x=*static_cast<KATObserver*>(p);auto z=x.weights();U spare=total-256,used=0;
  std::array<U,256> f{};unsigned best=0;S blo{};
  for(unsigned c=0;c<256;c++){
   R q=kr(probRatio(kr(z[c]),kr(x.T)));S s=q.lo;W mul=W(s.m)*spare;W v=0;
   if(s.m){
    if(s.e>=0){if(s.e>=128||mul>(~W(0)>>s.e))return 2;v=mul<<s.e;}
    else if(s.e>-128)v=mul>>(-s.e);
   }
   if(v>spare||W(used)+v+1>total)return 2;
   f[c]=U(v)+1;used+=f[c];if(c==0||cmpS(s,blo)>0){blo=s;best=c;}
  }
  f[best]+=total-used;out[0]=0;for(unsigned c=0;c<256;c++)out[c+1]=out[c]+f[c];
  return out[256]==total?0:2;
 }catch(...){return 2;}
}
