// Native arbitrary PST1 observer. The portable CP is decoded/verified by
// the existing Python reader; this packet is only an execution layout.
// Reuse actual frozen FNG AC and directed arithmetic, no learned-law change.
#include "frozen_context_native.cpp"
namespace pst_online {
using frozen_context::Model;
using frozen_context::SessionStats;
using frozen_context::inc;
using frozen_context::proper;
using frozen_context::timecheck;
using frozen_context::wb;
using frozen_context::hash;
static constexpr UI NONE=UINT32_MAX;
struct InRow{U base,off,n;};
struct InWeight{U byte,ticket;};
// tag: identity, constant, sparse identity, sparse constant, dense, composition.
// Source/dest fields use the model state width; sparse arrays are SoA.
struct InMap{U tag,off,n,arg,aux;};
struct InGuard{U off,n,op;};
struct Row{U base,off,n;W den;};
struct Weight{U ticket;uint8_t byte;};
struct GN{UI first=0,degree=0,accept=NONE;};
struct GE{UI dest;uint8_t byte;};
struct GT{UI dest,next;uint8_t byte;};
struct Prefix{UI node=NONE,op=0;};
struct Plan{
 U states=0,weights=0,maps=0,map_bytes=0,composition_maps=0,guards=0,guard_nodes=0,guard_edges=0,
 state_width=0,op_width=0,route=0,prefix_rows=0,dense_bytes=0,own_named=0,base_named=0,peak_named=0,
 horizon=0,direct_query_proxy=0,prefix_query_proxy=0,dense_query_proxy=0,optional_refused=0;
 double seconds=0;
};
struct Stats{
 SessionStats base{};
 U queries=0,observed=0,warm=0,guard_queries=0,guard_comparisons=0,prefix_reads=0,dense_reads=0,
 map_steps=0,map_comparisons=0,interval_map=0,exact_word_map=0,big_map=0,unresolved_map=0,
 samples=0,own_named=0,base_named=0,ac=0,private_state=0,route=0;
};
struct View{U begin,score,end,split;UI primary,secondary;};
struct Replay{U views=0,views_done=0,requested=0,observed=0,scored=0,warm=0,reason=0,named_external=0;double seconds=0;};
struct Generation{U requested=0,bytes=0,attempted=0,resolved=0,reason=0,mode=0,named_external=0;double seconds=0;};
static_assert(sizeof(InRow)==24&&sizeof(InWeight)==16&&sizeof(InMap)==40&&sizeof(InGuard)==24&&sizeof(View)==40&&sizeof(Replay)==72&&sizeof(Generation)==64);
static unsigned width(U n){if(!n||n>UINT32_MAX)throw std::invalid_argument("PST state/operator extent");return n<=256?1:n<=65536?2:4;}
static UI getn(const uint8_t*p,unsigned w){UI z=0;for(unsigned i=0;i<w;i++)z|=UI(p[i])<<(8*i);return z;}
static void putn(uint8_t*p,unsigned w,UI z){for(unsigned i=0;i<w;i++)p[i]=uint8_t(z>>(8*i));}
static unsigned key(UI leaf,unsigned c,unsigned mode,uint8_t*out){
 unsigned n=0;if(mode)out[n++]=uint8_t(c);
 do{unsigned x=leaf&127;leaf>>=7;out[n++]=uint8_t(x|(leaf?128:0));}while(leaf);
 if(!mode)out[n++]=uint8_t(c);return n;
}
class Native{
 public:
 Model*B;U mem;UI K,def,ac=0,s=0;unsigned mode,sw,ow;Plan pl;Stats st;
 std::vector<Row>rows;std::vector<Weight>weights;std::vector<InMap>maps;std::vector<uint8_t>Mdata;
 std::vector<GN>G;std::vector<GE>E;std::vector<Prefix>P;std::vector<uint8_t>D;
 std::vector<UI>stack;std::mt19937_64 rng;U last_map_key=UINT64_MAX;int last_map=-1;
 U named()const{return checked(W(sizeof(Native))+W(rows.capacity())*sizeof(Row)+W(weights.capacity())*sizeof(Weight)
  +W(maps.capacity())*sizeof(InMap)+W(Mdata.capacity())+W(G.capacity())*sizeof(GN)+W(E.capacity())*sizeof(GE)
  +W(P.capacity())*sizeof(Prefix)+W(D.capacity())+W(stack.capacity())*sizeof(UI));}
 void cap(W extra=0){W q=W(named())+B->named()+extra;if(q>mem)throw std::length_error("PST combined named cap");pl.peak_named=std::max(pl.peak_named,checked(q));}
 Native(Model*b,U n,const InRow*r,U nr,const InWeight*w,U nw,const InMap*f,U nf,const uint8_t*md,U nm,
        const InGuard*g,U ng,const uint8_t*gd,U Gbytes,U default_op,int keymode,U horizon,U memory,int route,U seed,double seconds):
 B(b),mem(memory),K(UI(n)),def(UI(default_op)),mode(keymode),sw(width(n)),ow(width(nf)),rng(seed){
  auto start=Clock::now();
  if(!B||memory>B->mem||nr!=n||!r||!f||default_op>=nf||keymode<0||keymode>1||route<0||route>3||
     (nw&&!w)||(nm&&!md)||(ng&&!g)||(Gbytes&&!gd)||Gbytes>SIZE_MAX||nm>SIZE_MAX||nw>SIZE_MAX/sizeof(Weight))throw std::invalid_argument("PST packet");
  // Exact trie node extent for sorted distinct guard spellings, not
  // sum of lengths when prefixes are shared. Packet bytes still charged.
  U nodes=1,at=0,prev_off=0,prev_len=0;
  for(U j=0;j<ng;j++){auto z=g[j];if(z.off!=at||!z.n||z.n>Gbytes-at||z.op>=nf)throw std::invalid_argument("PST guard extent");
   U l=0;if(j){while(l<std::min(prev_len,z.n)&&gd[prev_off+l]==gd[at+l])++l;
    if(l==z.n||l<prev_len&&gd[prev_off+l]>=gd[at+l])throw std::invalid_argument("PST sorted distinct guard");}
   nodes=checked(W(nodes)+z.n-l);if(nodes>=UINT32_MAX)throw std::length_error("PST guard node IDs");prev_off=at;prev_len=z.n;at+=z.n;
  }if(at!=Gbytes)throw std::invalid_argument("PST guard trailing extent");
  W packet=W(nr)*sizeof(InRow)+W(nw)*sizeof(InWeight)+W(nf)*sizeof(InMap)+nm+W(ng)*sizeof(InGuard)+Gbytes;
  bool hascomp=false;for(U j=0;j<nf;j++)hascomp=hascomp||f[j].tag==5;
  W upper=W(sizeof(Native))+W(n)*sizeof(Row)+W(nw)*sizeof(Weight)+W(nf)*sizeof(InMap)+nm
     +W(nodes)*(sizeof(GN)+sizeof(GE)+sizeof(GT))+sizeof(std::array<GE,256>)+(hascomp?W(nf)*sizeof(UI):0);
  if(upper+B->named()+packet>mem||upper>SIZE_MAX)throw std::length_error("PST mandatory preparation bound");
  rows.reserve(n);weights.reserve(nw);U pos=0;
  for(U j=0;j<n;j++){
   timecheck(start,seconds);auto x=r[j];if(!x.base||x.off!=pos||x.n>256||x.n>nw-pos)throw std::invalid_argument("PST positive residual row");
   Row q{x.base,pos,x.n,W(x.base)};U prev=UINT64_MAX;
   for(U i=0;i<x.n;i++){auto z=w[pos++];if(z.byte>=256||!z.ticket||(prev!=UINT64_MAX&&z.byte<=prev))throw std::invalid_argument("PST sparse row");
    prev=z.byte;weights.push_back({z.ticket,uint8_t(z.byte)});q.den+=z.ticket;}
   rows.push_back(q);
  }if(pos!=nw)throw std::invalid_argument("PST residual extent");
  maps.assign(f,f+nf);if(nm)Mdata.assign(md,md+nm);pos=0;
  for(U j=0;j<nf;j++){
   timecheck(start,seconds);auto z=maps[j];if(z.off!=pos||z.tag>5)throw std::invalid_argument("PST map descriptor");
   W bytes=0;
   if(z.tag==0||z.tag==1||z.tag==5){
    if(z.n||z.tag==1&&z.arg>=n||z.tag==5&&(z.arg>=j||z.aux>=j))throw std::invalid_argument("PST empty map/compose");
    if(z.tag==5)++pl.composition_maps;
   }else if(z.tag==4){
    if(z.n!=n)throw std::invalid_argument("PST dense map");bytes=W(sw)*n;
   }else{
    if(!z.n||z.n>n||z.tag==3&&z.arg>=n)throw std::invalid_argument("PST sparse map");bytes=W(2)*sw*z.n;
   }
   if(bytes>nm-pos)throw std::invalid_argument("PST map extent");
   const uint8_t*p=bytes?Mdata.data()+pos:nullptr;
   if(z.tag==4){for(U i=0;i<n;i++){if(getn(p+sw*i,sw)>=n)throw std::invalid_argument("PST dense destination");}}
   else if(z.tag==2||z.tag==3){
    U last=UINT64_MAX;for(U i=0;i<z.n;i++){
     UI a=getn(p+sw*i,sw),d=getn(p+sw*(z.n+i),sw);
     if(a>=n||d>=n||(last!=UINT64_MAX&&a<=last)||d==(z.tag==2?a:UI(z.arg)))throw std::invalid_argument("PST sparse override");
     last=a;
    }
   }pos+=U(bytes);
  }if(pos!=nm)throw std::invalid_argument("PST map trailing");
  if(pl.composition_maps)stack.reserve(nf);
  G.reserve(size_t(nodes));G.push_back({});
  std::vector<GT>T;T.reserve(size_t(nodes));T.push_back({});pos=0;
  auto find=[&](UI v,unsigned c){for(UI e=G[v].first;e;e=T[e].next)if(T[e].byte==c)return T[e].dest;return UI(0);};
  for(U j=0;j<ng;j++){
   timecheck(start,seconds);auto z=g[j];if(z.off!=pos||!z.n||z.n>Gbytes-pos||z.op>=nf)throw std::invalid_argument("PST guard");
   UI v=0;for(U i=0;i<z.n;i++){unsigned c=gd[pos+i];UI a=find(v,c);
    if(!a){a=UI(G.size());G.push_back({});UI e=UI(T.size());T.push_back({a,G[v].first,uint8_t(c)});G[v].first=e;G[v].degree++;}
    v=a;
   }
   if(G[v].accept!=NONE)throw std::invalid_argument("duplicate PST guard");G[v].accept=UI(z.op);pos+=z.n;
  }if(pos!=Gbytes||G.size()!=nodes)throw std::invalid_argument("PST guard trailing");
  E.reserve(T.size()-1);U maxdegree=0;
  for(UI v=0;v<G.size();v++){
   std::array<GE,256>A{};U j=0;for(UI p=G[v].first;p;p=T[p].next)A[j++]={T[p].dest,T[p].byte};
   std::sort(A.begin(),A.begin()+j,[](GE a,GE b){return a.byte<b.byte;});
   G[v].first=UI(E.size());G[v].degree=UI(j);maxdegree=std::max(maxdegree,j);E.insert(E.end(),A.begin(),A.begin()+j);
  }
  cap(packet+W(T.capacity())*sizeof(GT)+sizeof(std::array<GE,256>));std::vector<GT>().swap(T);
  pl.states=n;pl.weights=nw;pl.maps=nf;pl.map_bytes=nm;pl.guards=ng;pl.guard_nodes=G.size();pl.guard_edges=E.size();pl.state_width=sw;pl.op_width=ow;pl.horizon=horizon;
  // Route proxy counts key bytes, sorted comparison upper and node reads.
  // A declared future H means named total B+H*Q, not measured speed.
  U cmp=wb(maxdegree)+1;U query=ng?1+6*(cmp+2):1,pquery=ng?cmp+3:1;
  pl.direct_query_proxy=query;pl.prefix_query_proxy=pquery;pl.dense_query_proxy=1;
  U F=B->F.size();W pbytes=W(F)*sizeof(Prefix),dbytes=W(F)*256*ow;
  W pbuild=W(F)*5*(cmp+2),dbuild=mode?W(F)*256*query:pbuild+W(F)*256*pquery;
  // Joint guard/base goto representation menu. AC failure traversals
  // amortize <= one per observed byte (depth increases by <=1);
  // use actual degree comparison upper. No GPU/CPU wall assertion.
  U base_degree=0;for(const auto&x:B->N)base_degree=std::max<U>(base_degree,x.degree);
  W acbytes=W(B->N.size())*256*sizeof(UI);
  W acsparse=W(2)*horizon*(wb(base_degree)+1),acdense=W(2)*B->N.size()*256+B->E.size()+horizon;
  bool existing=!B->dense.empty(),choose_ac=false,found=false;int chosen=1;W best=0,bestmem=0;
  for(int g0=1;g0<=3;g0++){
   if(route&&g0!=route||g0==2&&mode||!route&&g0>1&&(!horizon||!ng))continue;
   W gp=g0==1?0:g0==2?pbytes:dbytes,gw=g0==1?W(horizon)*query:g0==2?pbuild+W(horizon)*pquery:dbuild+horizon;
   for(int a=0;a<=1;a++){
    if(existing&&!a||!existing&&a&&!horizon)continue;
    W ap=a&&!existing?acbytes:0,aw=a?(existing?W(horizon):acdense):acsparse;
    W m=W(named())+B->named()+packet+gp+ap;if(m>mem)continue;
    if(!found||gw+aw<best||gw+aw==best&&m<bestmem){found=true;chosen=g0;choose_ac=a;best=gw+aw;bestmem=m;}
   }
  }if(!found)throw std::length_error("PST joint dispatch layout admission");
  try{
   if(chosen==2){
    if(W(named())+B->named()+packet+pbytes>mem||pbytes>SIZE_MAX)throw std::length_error("PST prefix table cap");
    std::vector<Prefix>A(static_cast<size_t>(F));for(UI l=0;l<F;l++){timecheck(start,seconds);A[l]=prefix(l,false);}P.swap(A);cap(packet);
   }else if(chosen==3){
    if(W(named())+B->named()+packet+dbytes>mem||dbytes>SIZE_MAX)throw std::length_error("PST dense dispatch cap");
    std::vector<uint8_t>A(static_cast<size_t>(dbytes));
    for(UI l=0;l<F;l++){timecheck(start,seconds);Prefix q;if(!mode)q=prefix(l,false);
     for(unsigned c=0;c<256;c++){UI o=mode?trie(l,c,false):finish(q,c,false);putn(A.data()+(U(l)*256+c)*ow,ow,o);}
    }D.swap(A);cap(packet);
    // Complete table is exact for all valid public leaves and bytes.
    // Release trie only after successful publication.
    std::vector<GN>().swap(G);std::vector<GE>().swap(E);
   }
  }catch(const std::bad_alloc&){
   if(route)throw;std::vector<Prefix>().swap(P);std::vector<uint8_t>().swap(D);chosen=1;++pl.optional_refused;
  }catch(const std::length_error&){
   if(route)throw;std::vector<Prefix>().swap(P);std::vector<uint8_t>().swap(D);chosen=1;++pl.optional_refused;
  }
  if(choose_ac&&!existing){
   try{B->dense_goto(2,horizon,W(named())+packet+(B->mem-mem),seconds,start);cap(packet);}
   catch(const std::bad_alloc&){std::vector<UI>().swap(B->dense);B->st.dense_bytes=0;B->st.named=B->named();++pl.optional_refused;}
   catch(const std::length_error&){std::vector<UI>().swap(B->dense);B->st.dense_bytes=0;B->st.named=B->named();++pl.optional_refused;}
  }
  pl.route=chosen;pl.prefix_rows=P.size();pl.dense_bytes=D.capacity();cap(packet);timecheck(start,seconds);
  pl.own_named=named();pl.base_named=B->named();pl.seconds=elapsed(start);
 }
 UI child(UI v,unsigned c,bool count){
  auto q=G[v];U a=q.first,b=a+q.degree;
  while(a<b){if(count)inc(st.guard_comparisons);U m=a+(b-a)/2;if(E[m].byte<c)a=m+1;else b=m;}
  if(a>=U(q.first)+q.degree)return 0;if(count)inc(st.guard_comparisons);return E[a].byte==c?E[a].dest:0;
 }
 UI trie(UI leaf,unsigned c,bool count){
  UI v=0,best=def;uint8_t k[6];unsigned n=key(leaf,c,mode,k);
  for(unsigned i=0;i<n;i++){UI a=child(v,k[i],count);if(!a)break;v=a;if(G[v].accept!=NONE)best=G[v].accept;}return best;
 }
 Prefix prefix(UI leaf,bool count){
  UI v=0,best=def;uint8_t k[6];unsigned n=key(leaf,0,0,k)-1;
  for(unsigned i=0;i<n;i++){UI a=child(v,k[i],count);if(!a)return {NONE,best};v=a;if(G[v].accept!=NONE)best=G[v].accept;}
  return {v,best};
 }
 UI finish(Prefix p,unsigned c,bool count){
  if(p.node==NONE)return p.op;UI a=child(p.node,c,count);return a&&G[a].accept!=NONE?G[a].accept:p.op;
 }
 UI action(UI l,unsigned c){
  if(l>=B->F.size()||c>=256)throw std::invalid_argument("PST action key");
  inc(st.guard_queries);
  if(!D.empty()){inc(st.dense_reads);return getn(D.data()+(U(l)*256+c)*ow,ow);}
  if(!P.empty()){inc(st.prefix_reads);return finish(P[l],c,true);}
  if(pl.guards==0)return def;return trie(l,c,true);
 }
 UI local(const InMap&z,UI v){
  if(z.tag==0)return v;if(z.tag==1)return UI(z.arg);
  const uint8_t*p=Mdata.data()+z.off;
  if(z.tag==4)return getn(p+U(v)*sw,sw);
  if(z.tag!=2&&z.tag!=3)throw std::logic_error("PST direct map tag");
  U a=0,b=z.n;while(a<b){inc(st.map_comparisons);U m=a+(b-a)/2;if(getn(p+m*sw,sw)<v)a=m+1;else b=m;}
  if(a<z.n){inc(st.map_comparisons);if(getn(p+a*sw,sw)==v)return getn(p+(z.n+a)*sw,sw);}
  return z.tag==2?v:UI(z.arg);
 }
 UI apply(UI op,UI v,Clock::time_point start,double seconds){
  if(op>=maps.size()||v>=K)throw std::logic_error("PST native map ID");
  if(maps[op].tag!=5){inc(st.map_steps);return local(maps[op],v);}
  stack.clear();stack.push_back(op);
  while(!stack.empty()){
   timecheck(start,seconds);UI j=stack.back();stack.pop_back();auto z=maps[j];inc(st.map_steps);
   if(z.tag==5){if(stack.size()+2>stack.capacity())throw std::length_error("PST compose stack");stack.push_back(UI(z.aux));stack.push_back(UI(z.arg));}
   else v=local(z,v);
  }return v;
 }
 U extra(UI state,unsigned c)const{
  auto r=rows[state];auto a=weights.begin()+r.off,b=a+r.n;
  auto i=std::lower_bound(a,b,c,[](Weight a,unsigned c){return a.byte<c;});return i!=b&&i->byte==c?i->ticket:0;
 }
 UI leaf()const{return B->N[ac].emit;}
 R probability(UI l,UI v,unsigned c){
  if(c>=256||v>=K)throw std::invalid_argument("PST target");
  inc(st.queries);auto r=rows[v];R q=B->probability(l,c,st.base);
  if(!r.n)return q;
  return proper(kd(kp(km(q,r.base),ki(extra(v,c))),r.den));
 }
 R probability(unsigned c){return probability(leaf(),s,c);}
 std::pair<UI,UI> next(unsigned c,Clock::time_point t,double seconds){
  if(c>=256)throw std::invalid_argument("PST observed byte");UI a=action(leaf(),c),v=apply(a,s,t,seconds),q=B->step(ac,c,st.base);
  return {q,v};
 }
 void commit(std::pair<UI,UI> q,bool warm=false){if(st.observed==UINT64_MAX||st.base.bytes==UINT64_MAX||warm&&st.warm==UINT64_MAX)throw std::overflow_error("PST observation counters");ac=q.first;s=q.second;++st.observed;++st.base.bytes;if(warm)++st.warm;}
 void reset(){ac=s=0;}
 R observe(unsigned c,Clock::time_point t,double seconds){timecheck(t,seconds);R q=probability(c);auto v=next(c,t,seconds);timecheck(t,seconds);commit(v);return q;}
 void advance(unsigned c,Clock::time_point t,double seconds){timecheck(t,seconds);auto v=next(c,t,seconds);timecheck(t,seconds);commit(v,true);}
 int greedy_impl(U bitcap,double seconds){
  auto t=Clock::now();UI l=leaf(),v=s;auto row=rows[v];
  if(!bitcap)bitcap=checked(W(B->F[l].bits)+wb(row.den));
  W scratch=sizeof(std::array<R,256>)+sizeof(std::array<bool,256>);
  if(W(named())+B->named()+scratch>mem)return -1;
  int bm=B->map(l,bitcap,seconds,mem-named()-U(scratch),st.base);
  if(!row.n)return bm;
  std::array<bool,256>keep{};
  if(bm<0)keep.fill(true);else keep[bm]=true;
  for(U i=row.off;i<row.off+row.n;i++)keep[weights[i].byte]=true;
  // Sparse candidates exact: every byte outside extras has proportional base;
  // lexicographic base MAP dominates it (strictly if base MAP has an extra).
  std::array<R,256>A{};int best=-1;
  for(unsigned c=0;c<256;c++)if(keep[c]){
   timecheck(t,seconds);A[c]=probability(l,v,c);
   if(best<0||cmpS(A[c].lo,A[best].lo)>0)best=c;
  }
  bool ok=true;for(unsigned c=0;c<256;c++)if(keep[c]&&int(c)!=best){
   int z=cmpS(A[best].lo,A[c].hi);if(z<0||(z==0&&int(c)<best))ok=false;
  }
  if(ok){inc(st.interval_map);return best;}
  // All base numerators share the same unnormalized denominator D.
  // Compare b*n_c+u_c*D; the residual denominator is common too.
  if(B->F[l].D&&row.den<=~W(0)/B->F[l].D){
   W val=0;best=-1;for(unsigned c=0;c<256;c++)if(keep[c]){
    timecheck(t,seconds);W z=W(row.base)*B->numerator(l,c)+W(extra(v,c))*B->F[l].D;
    if(best<0||z>val){val=z;best=c;}
   }inc(st.exact_word_map);return best;
  }
  W bits=W(B->F[l].bits)+wb(row.den);
  if(bits>bitcap||W(named())+B->named()+scratch+W(8)*((bits+7)/8)>mem){inc(st.unresolved_map);return -1;}
  Big den=256;for(UI q=l;q;q=B->F[q].parent){timecheck(t,seconds);den*=Model::bigword(B->F[q].den);}
  Big val;best=-1;
  for(unsigned c=0;c<256;c++)if(keep[c]){
   auto n=B->big_numerator(l,c,bitcap,t,seconds);Big z=n*Model::bigword(row.base)+den*Model::bigword(extra(v,c));
   if(best<0||z>val){val=std::move(z);best=c;}
  }inc(st.big_map);return best;
 }
 int greedy(U bitcap,double seconds){
  U k=(U(leaf())<<32)|s;if(last_map_key==k&&last_map>=0)return last_map;
  int q=greedy_impl(bitcap,seconds);if(q>=0){last_map_key=k;last_map=q;}return q;
 }
 W draw(W n,Clock::time_point t,double seconds){
  if(!n)throw std::logic_error("PST sample denominator");U k=wb(n-1);if(!k)return 0;
  for(;;){timecheck(t,seconds);W x=k<=64?W(rng()):W(rng())<<64|rng();if(k<128)x&=(W(1)<<k)-1;if(x<n)return x;}
 }
 unsigned sample(double seconds){
  auto t=Clock::now();auto r=rows[s];W z=draw(r.den,t,seconds);inc(st.samples);
  if(z>=r.base){z-=r.base;for(U j=r.off;j<r.off+r.n;j++){if(z<weights[j].ticket)return weights[j].byte;z-=weights[j].ticket;}throw std::logic_error("PST sampler row sum");}
  for(UI l=leaf();l;){timecheck(t,seconds);auto q=B->F[l];z=draw(q.den,t,seconds);
   if(z<q.lambda){l=q.parent;continue;}z-=q.lambda;
   for(U j=q.off;j<q.off+q.n;j++){if(z<B->A[j].ticket)return B->A[j].byte;z-=B->A[j].ticket;}throw std::logic_error("base sampler row sum");
  }return unsigned(rng()&255);
 }
 U suffix(uint8_t*out,U capacity,Clock::time_point t,double seconds){
  U n=B->N[ac].depth;if(!out)return n;if(capacity<n)throw std::length_error("PST public suffix output cap");cap(n);UI v=ac;
  for(U j=n;j;j--){timecheck(t,seconds);U e=0;while(e<B->E.size()&&B->E[e].dst!=v){timecheck(t,seconds);++e;}
   if(e==B->E.size())throw std::logic_error("PST AC parent edge");out[j-1]=B->E[e].byte;
   auto i=std::upper_bound(B->N.begin(),B->N.end(),e,[](U x,const frozen_context::Node&z){return x<z.first;});
   if(i==B->N.begin())throw std::logic_error("PST AC parent index");--i;
   if(e>=U(i->first)+i->degree)throw std::logic_error("PST AC parent range");v=UI(i-B->N.begin());
  }if(v)throw std::logic_error("PST AC root");return n;
 }
 Stats stats(){st.own_named=named();st.base_named=B->named();st.ac=ac;st.private_state=s;st.route=pl.route;return st;}
 Generation generate(uint8_t*out,U n,int mode0,U bitcap,double seconds){
  auto t=Clock::now();if(n&&!out||mode0<0||mode0>1)throw std::invalid_argument("PST generation packet");cap(n);
  Generation r;r.requested=n;r.mode=mode0;r.named_external=n;
  try{for(U i=0;i<n;i++){
   timecheck(t,seconds);++r.attempted;double rem=seconds-elapsed(t);int c=mode0?int(sample(rem)):greedy(bitcap,rem);
   if(c<0){r.reason=1;break;}++r.resolved;auto v=next(unsigned(c),t,seconds);timecheck(t,seconds);commit(v);out[r.bytes++]=uint8_t(c);
  }}catch(...){r.reason=2;}r.seconds=elapsed(t);return r;
 }
 Replay replay(const uint8_t*raw,U n,const View*views,U nv,U lanes,R*out,U*counts,double seconds){
  auto t=Clock::now();if(n&&!raw||nv&&!views||!lanes||!out||!counts)throw std::invalid_argument("PST replay packet");
  // Both raw and view/output packets remain externally owned and charged.
  W external=W(n)+W(nv)*sizeof(View)+W(lanes)*(sizeof(R)+sizeof(U));cap(external);
  Replay r;r.views=nv;r.named_external=checked(external);
  for(U j=0;j<lanes;j++){out[j]=one();counts[j]=0;}
  for(U j=0;j<nv;j++){auto a=views[j];
   if(a.begin>a.score||a.score>a.split||a.split>a.end||a.end>n||a.primary>=lanes||
    (a.secondary!=NONE&&(a.secondary>=lanes||a.secondary==a.primary)))throw std::invalid_argument("PST replay view");
   r.requested=checked(W(r.requested)+a.end-a.begin);
  }
  try{
   for(U j=0;j<nv;j++){
    timecheck(t,seconds);reset();auto a=views[j];
    for(U i=a.begin;i<a.end;i++){
     timecheck(t,seconds);unsigned c=raw[i];
     if(i<a.score){advance(c,t,seconds);++r.warm;++r.observed;continue;}
     R p=probability(c);auto v=next(c,t,seconds);R q=kt(out[a.primary],p);bool second=a.secondary!=NONE&&i>=a.split;
     R w;if(second)w=kt(out[a.secondary],p);timecheck(t,seconds);
     // Precheck all counters before publication of this accepted observation.
     if(counts[a.primary]==UINT64_MAX||(second&&counts[a.secondary]==UINT64_MAX)||st.observed==UINT64_MAX||st.base.bytes==UINT64_MAX)throw std::overflow_error("PST replay counter");
     out[a.primary]=q;++counts[a.primary];if(second){out[a.secondary]=w;++counts[a.secondary];}
     commit(v);++r.observed;++r.scored;
    }++r.views_done;
   }
  }catch(...){r.reason=2;}r.seconds=elapsed(t);return r;
 }
};
extern "C" void* pst_new(void*b,U n,const InRow*r,U nr,const InWeight*w,U nw,const InMap*f,U nf,const void*md,U nm,
 const InGuard*g,U ng,const void*gd,U gn,U def,int mode,U horizon,U memory,int route,U seed,double seconds,Plan*out,int*rc)noexcept{
 try{if(!out||!rc)return nullptr;*rc=2;auto p=std::make_unique<Native>(static_cast<Model*>(b),n,r,nr,w,nw,f,nf,static_cast<const uint8_t*>(md),nm,g,ng,static_cast<const uint8_t*>(gd),gn,def,mode,horizon,memory,route,seed,seconds);*out=p->pl;*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void pst_free(void*p)noexcept{delete static_cast<Native*>(p);}
extern "C" int pst_reset(void*p)noexcept{try{static_cast<Native*>(p)->reset();return 0;}catch(...){return 2;}}
extern "C" int pst_probability(void*p,unsigned c,R*out)noexcept{try{*out=static_cast<Native*>(p)->probability(c);return 0;}catch(...){return 2;}}
extern "C" int pst_weights(void*p,R*out)noexcept{try{auto&m=*static_cast<Native*>(p);m.cap(256*sizeof(R));for(unsigned c=0;c<256;c++)out[c]=m.probability(c);return 0;}catch(...){return 2;}}
extern "C" int pst_observe(void*p,unsigned c,double seconds,R*out)noexcept{try{*out=static_cast<Native*>(p)->observe(c,Clock::now(),seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_advance(void*p,unsigned c,double seconds)noexcept{try{static_cast<Native*>(p)->advance(c,Clock::now(),seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_greedy(void*p,U cap,double seconds,int*out)noexcept{try{*out=static_cast<Native*>(p)->greedy(cap,seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_sample(void*p,double seconds,unsigned*out)noexcept{try{*out=static_cast<Native*>(p)->sample(seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_suffix(void*p,void*out,U cap,U*len,double seconds)noexcept{try{if(!p||!len)return 2;*len=static_cast<Native*>(p)->suffix(static_cast<uint8_t*>(out),cap,Clock::now(),seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_stats(void*p,Stats*out)noexcept{try{*out=static_cast<Native*>(p)->stats();return 0;}catch(...){return 2;}}
extern "C" int pst_generate(void*p,void*out,U n,int mode,U bitcap,double seconds,Generation*r)noexcept{try{*r=static_cast<Native*>(p)->generate(static_cast<uint8_t*>(out),n,mode,bitcap,seconds);return 0;}catch(...){return 2;}}
extern "C" int pst_replay(void*p,const void*raw,U n,const View*v,U nv,U lanes,R*out,U*counts,double seconds,Replay*r)noexcept{
 try{*r=static_cast<Native*>(p)->replay(static_cast<const uint8_t*>(raw),n,v,nv,lanes,out,counts,seconds);return 0;}catch(...){return 2;}
}
} // namespace pst_online

