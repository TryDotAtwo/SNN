// Generic exact online preceding-byte directional donor kernel.
// Existing KAT1/ RKT1 / STK1 checkpoint decoding supplies immutable rows.
#include "semantic_context_online.cpp"
struct MKEntry{U donor,lo,hi;W weight()const{return W(hi)<<64|lo;}};
struct MKRows{
 Param B;std::array<U,257>off{};std::vector<MKEntry>E;U maxrow=0;
 MKRows(std::string base,const U*ofs,U n,const MKEntry*row):B(Param::parse(std::move(base))){
  if(!ofs||ofs[0]||ofs[256]!=n||n>65536||n&&!row)throw std::invalid_argument("directional kernel rows");
  std::copy(ofs,ofs+257,off.begin());if(n)E.assign(row,row+n);
  for(U q=0;q<256;q++){
   if(off[q]>off[q+1]||off[q+1]>n)throw std::invalid_argument("directional row offsets");
   U last=UINT64_MAX;for(U j=off[q];j<off[q+1];j++){
    auto x=E[j];if(x.donor>=256||!x.weight()||last!=UINT64_MAX&&x.donor<=last)throw std::invalid_argument("directional canonical pair");last=x.donor;
   }
   maxrow=std::max(maxrow,off[q+1]-off[q]);
  }
 }
 W payload()const{return sizeof(off)+W(E.capacity())*sizeof(MKEntry)+B.wire.capacity();}
 W lookup(unsigned q,unsigned d)const{
  auto a=E.begin()+off[q],b=E.begin()+off[q+1],x=std::lower_bound(a,b,U(d),[](const MKEntry&a,U d){return a.donor<d;});
  return x!=b&&x->donor==d?x->weight():0;
 }
};
struct MKInt{
 U x=0,y=0,z=0;
 MKInt()=default;explicit MKInt(U a):x(a){}
 void addmul(W a,U b){
  if(!a||!b)return;
  W p=W(U(a))*b,q=W(U(a>>64))*b,l=W(x)+U(p);x=U(l);
  W h=W(y)+U(p>>64)+U(q)+U(l>>64);y=U(h);
  W g=W(z)+U(q>>64)+U(h>>64);if(g>UINT64_MAX)throw std::overflow_error("directional donor U192");z=U(g);
 }
 bool zero()const{return !(x||y||z);}
 bool less(const MKInt&o)const{return z!=o.z?z<o.z:y!=o.y?y<o.y:x<o.x;}
 W low()const{return W(y)<<64|x;}
 S endpoint(bool up)const{
  if(!z)return ks(norm(low(),0,up));
  unsigned s=64-__builtin_clzll(z);U top;bool rest;
  if(s==64){top=z;rest=x||y;}
  else {top=z<<(64-s)|y>>s;rest=x||(y&((U(1)<<s)-1));}
  I e=64+s;
  if(up&&rest){if(top==UINT64_MAX)return ks({U(1)<<63,e+1});++top;}
  return ks({top,e});
 }
 R interval()const{return kr({endpoint(false),endpoint(true)});}
};
static R mkdivide(R a,const MKInt&d){
 if(d.zero())throw std::runtime_error("directional donor denominator");
 if(!d.z)return kd(a,d.low());R q=d.interval();kr(a);return kr({divideS(a.lo,q.hi,false),divideS(a.hi,q.lo,true)});
}
static R mkmultiply(R a,const MKInt&n){return n.z?kt(a,n.interval()):km(a,n.low());}
struct MKCF{MKInt count,total;};
struct MKStats{
 U bytes,queries,ambiguous,peak_copy,S_payload,S_nodes,S_ring,S_index_queries,S_scan_queries,S_scan_bytes,S_updates,S_drops,
   ppm_used,ppm_dropped,pairs,maxrow,head_snapshot,head_scan,head_scan_bytes,head_alive,peak_head_alive,cache_named,occ_named,occ_peak,named,failed;
};
struct MKObserver{
 MKRows M;U H,L,mem,rowsmem;ContextShared S0;
 R A=one(),T=one();std::vector<R>P,Qp;std::vector<UI>state,next;
 U calls=0,ambiguous=0,peak_copy=0,head_snapshot=0,head_scan=0,head_scan_bytes=0,head_alive=0,peak_head_alive=0,peak_named=0;
 bool failed=false;
 static W cache_count(U L,U maxrow){return (W(L)+1)*maxrow;}
 static W scratch(){return sizeof(std::array<MKCF,256>)+sizeof(std::array<CF,256>)+sizeof(std::array<R,256>);}
 static W reserve(const MKRows&M,U L,bool index){
  return M.payload()+W(L+1)*2*sizeof(R)+scratch()+(index?cache_count(L,M.maxrow)*2*sizeof(UI):0);
 }
 static int route(const MKRows&M,U L,U h,U memory,int mode){
  if(mode<0||mode>2)throw std::invalid_argument("directional source route");
  if(reserve(M,L,false)>=memory)throw std::length_error("directional base payload");
  if(mode==1||!M.B.b)return 1;
  W keep=reserve(M,L,true);
  if(keep>=memory){if(mode==2)throw std::length_error("directional forced cache");return 1;}
  // Existing occurrence source submits its exact own admission.
  if(!ContextShared::nodecap(M.B,h,1,U(W(memory)-keep),mode)){
   if(mode==2)throw std::length_error("directional forced source");return 1;
  }
  return 2;
 }
 static U source_mem(const MKRows&M,U L,U h,U memory,int mode){
  return U(W(memory)-reserve(M,L,route(M,L,h,memory,mode)==2));
 }
 static U extent(const Param&B,U H,U memory){
  U L=ppm_l(B,H,memory);
  W per=W(B.D+2)*bbits(H+256)+bbits(B.T)+bbits(intervals(H,B.K))+128+8*W(L)+4*W(B.D+2);
  W limit=W(std::numeric_limits<I>::max()/4)-4096;if(W(H)>limit/per)throw std::length_error("directional scaled exponent horizon");return L;
 }
 MKObserver(std::string z,const U*o,U n,const MKEntry*r,U h,U memory,int mode):
  M(std::move(z),o,n,r),H(h),L(extent(M.B,h,memory)),mem(memory),rowsmem(checked(M.payload())),
  S0(M.B,h,1,source_mem(M,L,h,memory,mode),route(M,L,h,memory,mode)),P(L+1),Qp(L+1){
  if(S0.indexed){
   W k=cache_count(L,M.maxrow);if(k>SIZE_MAX||k*sizeof(UI)>mem)throw std::length_error("directional active-state cache");
   state.resize(size_t(k));next.resize(size_t(k));
  }
  cap();
 }
 void cap(){
  W z=W(S0.payload())+M.payload()+W(P.capacity()+Qp.capacity())*sizeof(R)+W(state.capacity()+next.capacity())*sizeof(UI)+scratch();
  if(z>mem||z>SIZE_MAX)throw std::length_error("directional named payload");peak_named=std::max(peak_named,checked(z));
 }
 void ready(){
  if(failed||S0.failed)throw std::runtime_error("failed directional session");
  S0.prepare();if(!S0.indexed&&!state.empty()){std::vector<UI>().swap(state);std::vector<UI>().swap(next);head_alive=0;}cap();
 }
 unsigned query(U age)const{
  if(age>=S0.t)throw std::runtime_error("directional missing query byte");return uint8_t(S0.raw[S0.t-age-1]);
 }
 UI node(U age,U j,unsigned q){
  if(!S0.indexed)return 0;
  return age?state[size_t(W(age)*M.maxrow+j-M.off[q])]:S0.find(0,unsigned(M.E[j].donor));
 }
 MKInt denominator(){
  U t=S0.t;if(!t)return MKInt{};unsigned q=query(0);MKInt D(intervals(t,M.B.K));
  if(S0.indexed){
   for(U j=M.off[q];j<M.off[q+1];j++){
    UI v=node(0,j,q);if(v){CF c=S0.snapshot(v,t-1,1);D.addmul(M.E[j].weight(),c.total);head_snapshot++;}
   }
  }else{
   head_scan++;head_scan_bytes=checked(W(head_scan_bytes)+t);
   for(U p=1;p<t;p++)D.addmul(M.lookup(q,uint8_t(S0.raw[p-1])),std::min(M.B.K,t-p));
  }return D;
 }
 R literal(){return S0.t&&M.B.b?kg(A,M.B.a,M.B.T):A;}
 R copy(){if(!S0.t||!M.B.b)return {};return mkdivide(kg(A,M.B.b,M.B.T),denominator());}
 template<class Fn>void each(Fn f){
  R v=copy();if(v.hi.m)f(U(0),v);
  for(U l=1;l<L&&l<=S0.t;l++)if(P[l].hi.m)f(l,P[l]);
 }
 // Whole alternative preceding-byte support in direct causal fallback.
 template<class Fn>void scan(U age,Fn f){
  U i=S0.t-age,r=age+1;if(!i||age>=M.B.K||i<r)return;
  unsigned q=query(age);head_scan++;head_scan_bytes=checked(W(head_scan_bytes)+W(i-r+1)*(age+1));
  for(U p=0;p+r<=i;p++){
   if(age&&std::memcmp(S0.raw.data()+p,S0.raw.data()+i,size_t(age)))continue;
   U total=std::min(M.B.K,i-p)-age;W w=p?M.lookup(q,uint8_t(S0.raw[p-1])):0;f(uint8_t(S0.raw[p+age]),total,w);
  }
 }
 std::array<MKCF,256> all(U age){
  std::array<MKCF,256>Z{};if(age>=M.B.K||age>=S0.t)return Z;
  if(!S0.indexed){
   scan(age,[&](unsigned c,U n,W w){Z[c].count.addmul(1,1);Z[c].count.addmul(w,1);Z[c].total.addmul(1,n);Z[c].total.addmul(w,n);});return Z;
  }
  auto C=static_cast<OccurrenceShared&>(S0).all(age);
  for(unsigned c=0;c<256;c++){Z[c].count=MKInt(C[c].count);Z[c].total=MKInt(C[c].total);}
  U i=S0.t-age;unsigned q=query(age);
  for(U j=M.off[q];j<M.off[q+1];j++){
   UI v=node(age,j,q);if(!v)continue;
   for(UI c=S0.N[v].first;c;c=S0.N[c].next){
    CF a=S0.snapshot(c,i,age+1);head_snapshot++;auto&b=Z[S0.N[c].byte];
    b.count.addmul(M.E[j].weight(),a.count);b.total.addmul(M.E[j].weight(),a.total);
   }
  }return Z;
 }
 MKCF one_count(U age,unsigned c,bool advance){
  MKCF Z{};if(age>=M.B.K||age>=S0.t)return Z;
  if(!S0.indexed){
   scan(age,[&](unsigned d,U n,W w){if(c==d){Z.count.addmul(1,1);Z.count.addmul(w,1);Z.total.addmul(1,n);Z.total.addmul(w,n);}});return Z;
  }
  CF x=S0.extension(age,c);Z.count=MKInt(x.count);Z.total=MKInt(x.total);
  U i=S0.t-age;unsigned q=query(age);
  for(U j=M.off[q];j<M.off[q+1];j++){
   UI v=node(age,j,q);if(!v)continue;UI w=S0.find(v,c);if(!w)continue;
   CF a=S0.snapshot(w,i,age+1);head_snapshot++;Z.count.addmul(M.E[j].weight(),a.count);Z.total.addmul(M.E[j].weight(),a.total);
   // For this launch and preceding key, donor choices can only
   // shrink. No positive strict prefix means no future extension.
   if(advance&&a.total>a.count){
    if(age+1>=L)throw std::runtime_error("directional strict cache extent");
    next[size_t(W(age+1)*M.maxrow+j-M.off[q])]=w;head_alive++;
   }
  }return Z;
 }
 std::array<R,256> weights(){
  ready();auto z=S0.base_vec();R a=literal();for(auto&x:z)x=kt(x,a);
  each([&](U age,R v){auto Q=all(age);for(unsigned c=0;c<256;c++)if(!Q[c].total.zero())z[c]=kp(z[c],mkmultiply(v,Q[c].total));});
  calls++;cap();return z;
 }
 int greedy(){auto z=weights();unsigned best=0;for(unsigned c=1;c<256;c++)if(cmpS(z[c].lo,z[best].lo)>0)best=c;
  for(unsigned c=0;c<256;c++)if(c!=best&&cmpS(z[best].lo,z[c].hi)<=0){ambiguous++;return -1;}return int(best);
 }
 R observe(unsigned c){
  if(c>=256)throw std::invalid_argument("directional byte");ready();
  R a=kt(literal(),S0.base_prob(c)),t=a;std::fill(Qp.begin(),Qp.end(),R{});std::fill(next.begin(),next.end(),0);U active=0;head_alive=0;
  each([&](U l,R v){
   auto q=one_count(l,c,true);if(q.total.less(q.count))throw std::runtime_error("directional strict count");
   if(!q.count.zero())a=kp(a,mkmultiply(v,q.count));if(!q.total.zero())t=kp(t,mkmultiply(v,q.total));
   if(q.count.less(q.total)){if(l+1>=L)throw std::runtime_error("directional pending extent");Qp[l+1]=v;active++;}
  });
  R p=kr(probRatio(kr(t),kr(T)));A=a;T=t;P.swap(Qp);state.swap(next);S0.append(c);
  peak_copy=std::max(peak_copy,active);peak_head_alive=std::max(peak_head_alive,head_alive);cap();return p;
 }
};
extern "C" void* mk_new(const void*z,U n,const U*off,U ne,const MKEntry*e,U H,U memory,int mode,int*rc)noexcept{
 try{if(!z||!rc||n>SIZE_MAX)return nullptr;*rc=2;if(!H||H>=UINT32_MAX||ne>65536||W(n)+W(ne)*sizeof(MKEntry)+257*sizeof(U)>memory)return nullptr;auto p=std::make_unique<MKObserver>(std::string((const char*)z,size_t(n)),off,ne,e,H,memory,mode);*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void mk_free(void*p)noexcept{delete static_cast<MKObserver*>(p);}
extern "C" int mk_weights(void*p,R*out)noexcept{
 try{auto&x=*static_cast<MKObserver*>(p);auto z=x.weights();std::copy(z.begin(),z.end(),out);return 0;}
 catch(...){if(p)static_cast<MKObserver*>(p)->failed=true;return 2;}
}
extern "C" int mk_greedy(void*p,int*out)noexcept{
 try{*out=static_cast<MKObserver*>(p)->greedy();return 0;}catch(...){if(p)static_cast<MKObserver*>(p)->failed=true;return 2;}
}
extern "C" int mk_observe(void*p,unsigned c,R*out)noexcept{
 try{*out=static_cast<MKObserver*>(p)->observe(c);return 0;}catch(...){if(p)static_cast<MKObserver*>(p)->failed=true;return 2;}
}
extern "C" int mk_mass(void*p,R*out)noexcept{
 try{auto&x=*static_cast<MKObserver*>(p);if(x.failed||x.S0.failed)return 2;out[0]=x.A;out[1]=x.T;return 0;}catch(...){return 2;}
}
extern "C" int mk_counts(void*p,U age,unsigned c,U*out)noexcept{
 try{auto&x=*static_cast<MKObserver*>(p);if(x.failed||x.S0.failed||!out||c>=256)return 2;
  x.ready();auto q=x.one_count(age,c,false);auto d=x.denominator();
  // For positive ages, cached context paths exist only if that COPY
  // launch has positive pending mass. Public arbitrary-age query is
  // deliberately refused otherwise, not reported as actual zero.
  if(age&&age<x.P.size()&&!x.P[age].hi.m)return 3;
  out[0]=q.count.x;out[1]=q.count.y;out[2]=q.count.z;out[3]=q.total.x;out[4]=q.total.y;out[5]=q.total.z;out[6]=d.x;out[7]=d.y;out[8]=d.z;return 0;
 }catch(...){return 2;}
}
extern "C" int mk_stats(void*p,MKStats*out)noexcept{
 try{auto&x=*static_cast<MKObserver*>(p);auto&s=x.S0;*out={s.t,x.calls,x.ambiguous,x.peak_copy,s.peak_payload,s.peak_nodes,s.peak_recent,
  s.index_queries,s.scan_queries,s.scan_bytes,s.updates,s.drops,s.used(),s.dropped(),x.M.E.size(),x.M.maxrow,x.head_snapshot,x.head_scan,x.head_scan_bytes,
  x.head_alive,x.peak_head_alive,checked(W(x.state.capacity()+x.next.capacity())*sizeof(UI)),s.os.occ_named,s.os.peak_occ_named,x.peak_named,U(x.failed||s.failed)};return 0;}catch(...){return 2;}
}
