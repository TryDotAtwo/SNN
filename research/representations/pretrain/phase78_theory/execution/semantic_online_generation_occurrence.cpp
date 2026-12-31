// Exact outward causal renewal observer + finite executable native words.
// Reuses audited Shared PPM/COPY source state and donor snapshot queries.
#include "ppm_cic_occurrence.hpp"
#include <memory>
struct SemWord {std::shared_ptr<const std::string> w;U at;R q;};
struct SemGen {
 Param B;U ga,gb,GT,H,L,mem;OccurrenceShared S0;R A=one(),T=one();std::vector<R>P,Qp;
 std::vector<SemWord>pending,fresh;bool ready=false;U calls=0,peak_pending=0,peak_native_bytes=0,peak_copy=0,ambiguous=0;
 static U nodecap(const Param&B,U H,U mem,int route){return OccurrenceShared::nodecap(B,H,mem,route);}
 SemGen(std::string z,U a,U b,U h,U memory,int route=0):B(Param::parse(z)),ga(a),gb(b),GT(checked(W(a)+b)),H(h),L(ppm_l(B,h,memory)),mem(memory),S0(B,h,nodecap(B,h,memory,route),true,0,h,memory,route),P(L+1),Qp(L+1){if(!ga||!gb)throw std::invalid_argument("semantic gate positive");}
 void cap(){W bytes=W(S0.payload())+W(P.capacity()+Qp.capacity())*sizeof(R)+W(pending.capacity()+fresh.capacity())*sizeof(SemWord);U sem=0;for(auto&x:pending)sem=checked(W(sem)+x.w->size());for(auto&x:fresh)sem=checked(W(sem)+x.w->size());bytes+=sem;peak_pending=std::max<U>(peak_pending,pending.size());peak_native_bytes=std::max(peak_native_bytes,sem);if(bytes>mem)throw std::length_error("semantic online named payload");}
 void launch(const char*z,U n){if(S0.failed||ready||n<12||std::memcmp(z,"NOL1",4))throw std::invalid_argument("native launch sequence");U k=u64(z+4),p=12;fresh.clear();R total{};
  for(U j=0;j<k;j++){if(p>n||n-p<8)throw std::invalid_argument("native word packet");U l=u64(z+p);p+=8;if(!l||p>n||l>n-p||n-p-l<sizeof(R))throw std::invalid_argument("native word length");auto w=std::make_shared<const std::string>(z+p,l);p+=l;R q;std::memcpy(&q,z+p,sizeof(R));p+=sizeof(R);if(!q.lo.m||q.lo.m<(U(1)<<63)||q.hi.m<(U(1)<<63)||cmpS(q.lo,q.hi)>0||cmpS(q.hi,integer(1))>0)throw std::invalid_argument("native word interval");
   // Separate native probability/semantic-gate exponent envelope from
   // the existing base PPM/COPY horizon proof. Refuse before scaling.
   auto magnitude=[](I e)->W{return e<0?W(-__int128(e)):W(e);};W e=std::max(magnitude(q.lo.e),magnitude(q.hi.e));W lim=W(std::numeric_limits<I>::max()/4)-4096;if(W(H)>lim/(e+bbits(GT)+128))throw std::length_error("native exponent horizon");total=plus(total,q);fresh.push_back({std::move(w),0,q});}
  if(p!=n||k&&(cmpS(total.lo,integer(1))>0||cmpS(total.hi,integer(1))<0))throw std::invalid_argument("native proper law");ready=true;cap();}
 R old()const{return fresh.empty()?A:rat(A,ga,GT);}
 R literal()const{R a=old();return S0.t&&B.b?rat(a,B.a,B.T):a;}
 R copy()const{R a=old();return S0.t&&B.b?rat(rat(a,B.b,B.T),1,intervals(S0.t,B.K)):R{};}
 template<class Fn>void copies(Fn&&fn){R q=copy();if(q.hi.m)fn(U(0),q);for(U l=1;l<L&&l<=S0.t;l++)if(P[l].hi.m)fn(l,P[l]);}
 template<class Fn>void words(Fn&&fn){for(auto&v:pending)fn(v);if(!fresh.empty()){R q=rat(A,gb,GT);for(auto&v:fresh){SemWord x{v.w,0,times(q,v.q)};fn(x);}}}
 std::array<R,256> weights(){if(!ready)throw std::invalid_argument("launch not set");S0.prepare();auto z=S0.base_vec();R a=literal();for(auto&v:z)v=times(v,a);copies([&](U i,R v){auto C=S0.all(i);for(unsigned c=0;c<256;c++)if(C[c].total)z[c]=plus(z[c],scaleR(v,C[c].total));});words([&](const SemWord&w){unsigned c=uint8_t((*w.w)[w.at]);z[c]=plus(z[c],w.q);});calls++;return z;}
 int greedy(){auto z=weights();unsigned best=0;for(unsigned c=1;c<256;c++)if(cmpS(z[c].lo,z[best].lo)>0)best=c;for(unsigned c=0;c<256;c++)if(c!=best&&cmpS(z[best].lo,z[c].hi)<=0){ambiguous++;return -1;}return int(best);}
 R observe(unsigned c,bool copy_barrier=false,bool native_barrier=false){if(S0.failed||c>=256||!ready)throw std::invalid_argument("observe");S0.prepare();R l=times(literal(),S0.base_prob(c)),a=l,t=l;std::fill(Qp.begin(),Qp.end(),R{});U ca=0;
  copies([&](U i,R v){CF z=S0.extension(i,c);if(copy_barrier)z.count=z.total;if(z.count)a=plus(a,scaleR(v,z.count));if(z.total)t=plus(t,scaleR(v,z.total));if(z.total>z.count){if(i+1>=L)throw std::runtime_error("copy pending cap");Qp[i+1]=v;ca++;}});
  std::vector<SemWord>N;words([&](const SemWord&w){if(uint8_t((*w.w)[w.at])!=c)return;t=plus(t,w.q);if(native_barrier||w.at+1==w.w->size())a=plus(a,w.q);else N.push_back({w.w,w.at+1,w.q});});R p=probRatio(t,T);A=a;T=t;P.swap(Qp);pending.swap(N);fresh.clear();ready=false;S0.append(c);peak_copy=std::max(peak_copy,ca);cap();return p;}
};
struct GenStats{U bytes,queries,ambiguous,peak_pending,peak_native_bytes,peak_copy,S_payload,S_nodes,S_ring,S_index_queries,S_scan_queries,S_scan_bytes,S_updates,S_drops,ppm_used,ppm_dropped;};
extern "C" void* semgen_new(const void*z,U n,U a,U b,U H,U mem,int*rc)noexcept{try{if(!rc)return nullptr;*rc=1;auto p=std::make_unique<SemGen>(std::string((const char*)z,n),a,b,H,mem);*rc=0;return p.release();}catch(...){if(rc)*rc=2;return nullptr;}}
extern "C" void semgen_free(void*p)noexcept{delete static_cast<SemGen*>(p);}
extern "C" int semgen_launch(void*p,const void*z,U n)noexcept{try{static_cast<SemGen*>(p)->launch((const char*)z,n);return 0;}catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}}
extern "C" int semgen_weights(void*p,R*out)noexcept{try{auto a=static_cast<SemGen*>(p)->weights();std::copy(a.begin(),a.end(),out);return 0;}catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}}
extern "C" int semgen_greedy(void*p,int*out)noexcept{try{*out=static_cast<SemGen*>(p)->greedy();return 0;}catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}}
extern "C" int semgen_observe(void*p,unsigned c,R*out)noexcept{try{*out=static_cast<SemGen*>(p)->observe(c);return 0;}catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}}
extern "C" int semgen_mass(void*p,R*out)noexcept{try{auto&q=*static_cast<SemGen*>(p);if(q.S0.failed)return 2;out[0]=q.A;out[1]=q.T;return 0;}catch(...){return 2;}}
extern "C" int semgen_stats(void*p,GenStats*out)noexcept{try{auto&q=*static_cast<SemGen*>(p);auto&s=q.S0;*out={s.t,q.calls,q.ambiguous,q.peak_pending,q.peak_native_bytes,q.peak_copy,s.peak_payload,s.peak_nodes,s.peak_recent,s.index_queries,s.scan_queries,s.scan_bytes,s.updates,s.drops,s.used(),s.dropped()};return 0;}catch(...){return 2;}}


extern "C" void* semgen_occ_new(const void*z,U n,U a,U b,U H,U mem,int route,int*rc)noexcept{
 try{if(!rc)return nullptr;*rc=1;auto p=std::make_unique<SemGen>(std::string((const char*)z,n),a,b,H,mem,route);*rc=0;return p.release();}catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" int semgen_observe_barrier(void*p,unsigned c,int copy_hit,int native_hit,R*out)noexcept{
 try{if(!p||!out||copy_hit<0||copy_hit>1||native_hit<0||native_hit>1)return 1;*out=static_cast<SemGen*>(p)->observe(c,copy_hit,native_hit);return 0;}
 catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}
}
extern "C" int semgen_occ_stats(void*p,OccStats*out)noexcept{
 try{if(!p||!out)return 1;auto&s=static_cast<SemGen*>(p)->S0;s.stat2();*out=s.os;return 0;}catch(...){return 2;}
}
extern "C" int semgen_occ_counts(void*p,U age,unsigned c,U*out)noexcept{
 try{if(!p||!out||c>=256)return 1;auto&s=static_cast<SemGen*>(p)->S0;auto q=s.extension(age,c);out[0]=q.count;out[1]=q.total;return 0;}catch(...){return 2;}
}

