// Separate streaming interface for identical benchmarked physical_context.cpp.
#include "physical_context.cpp"
template<class F> auto visit_model(Interface*p,F f){
 if(auto m=dynamic_cast<Model<uint16_t>*>(p))return f(*m);
 auto m=dynamic_cast<Model<U32>*>(p);require(m,"model");return f(*m);
}
extern "C" {
 U32 ps_root(Interface*p){return visit_model(p,[](auto&m){return m.start;});}
 int ps_next(Interface*p,U32 state,U8 y,U32*out){
  try{*out=visit_model(p,[&](auto&m){require(state<m.S,"state");return U32(m.next(state,y));});return 0;}catch(const std::exception&e){error=e.what();return -1;}
 }
 int ps_num(Interface*p,U32 state,int first,U8 y,U64*out){
  try{*out=visit_model(p,[&](auto&m){
    require(state<m.S,"state");auto r=first?m.bosid:U32(m.out[state]);U32 h=1;U64 n=1;
    for(int j=7;j>=0;j--){U32 b=(y>>j)&1,k=m.qval(r,U8(h-1));n*=b?k:256-k;h=2*h+b;}
    return n;
  });return 0;}catch(const std::exception&e){error=e.what();return -1;}
 }
 int ps_vector(Interface*p,U32 state,int first,U64*out){
  try{visit_model(p,[&](auto&m){require(state<m.S,"state");auto r=first?m.bosid:U32(m.out[state]);
    std::array<U64,512>a{};a[1]=1;for(U32 h=1;h<256;h++){U32 k=m.qval(r,U8(h-1));a[2*h]=a[h]*(256-k);a[2*h+1]=a[h]*k;}
    std::copy(a.begin()+256,a.end(),out);return 0;});return 0;
  }catch(const std::exception&e){error=e.what();return -1;}
 }
}
