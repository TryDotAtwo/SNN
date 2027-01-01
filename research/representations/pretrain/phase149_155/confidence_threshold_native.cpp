// Exact directed confidence threshold transport and robust RCP1 score.
// Same immutable original DGR set R32 + complete actual ROP parent graph.
// No old observer, no fitting, no raw loader.
#include "confidence_provider_native.cpp"
namespace confidence_threshold_native {
using namespace ncl_online;using namespace confidence_provider;
using public_odds_native::Rate;using public_odds_native::Score;
using public_odds_native::validateRate;using public_odds_native::point;using public_odds_native::predict;
using public_odds_native::denom;using public_odds_native::addQI;using public_odds_native::tick;
using QI=frozen_context::QI;
struct Cut{R value;uint32_t at,after;}; // exact rational cut bracket; at point, following open interval
struct Pair{U key;uint32_t product,pad;};
struct Head{U begin,end,dense,dep;uint32_t fixed[6];};
struct HCell{U key;uint32_t rate,pad;};
struct Input{
 const uint8_t*raw;U N;const R*q;const uint32_t*leaf;const U*off;U docs,leaves;const U*mask;
 const void*remote;U pwidth;const uint32_t*old_map;U old_warm;
 const uint32_t*recipe;const Rule*rules;U nr,warm;
 const uint32_t*product_map;const Pair*product_sparse;U nold,nrop,npair;
 const Rate*products;U nproduct;const U*toff;const Cut*cuts;U ncut;
 const uint32_t*head_map;const Head*heads;U nh;
 const uint32_t*dense;U ndense;const HCell*sparse;U nsparse;
 const Rate*rates;U nrate,ncode,pulled;
};
struct Stats{
 U requested=0,visited=0,docs=0,recipe_calls=0,head_calls=0,dependent_reads=0,used_writes=0,
  certified_writes=0,ambiguous_writes=0,ambiguous_cells=0,ambiguous_edges=0,
  q_reads=0,class_queries=0,cut_comps=0,code_pieces=0,rewards=0,edge_pairs=0,
  dense_docs=0,sparse_docs=0,tag_bytes_peak=0,node_peak=0,cell_peak=0,
  named=0,named_peak=0,log_calls=0,log_hits=0,complete=0,reason=0;
 double validate_seconds=0,mark_seconds=0,score_seconds=0,seconds=0;
};
static_assert(sizeof(Cut)==40&&sizeof(Pair)==16&&sizeof(Head)==56&&sizeof(HCell)==16&&sizeof(Input)==296&&sizeof(Stats)==256);
using Scalar=public_odds_native::Scalar; // actual normalized dyadic
static Scalar minS(Scalar a,Scalar b){return cmpS(a,b)<=0?a:b;}
static Scalar maxS(Scalar a,Scalar b){return cmpS(a,b)>=0?a:b;}
// A threshold represented by adjacent normalized dyadics. If it is
// not exactly dyadic, no legal endpoint lies strictly between them.
static bool adjacent(R x){
 if(!cmpS(x.lo,x.hi))return true;
 if(!x.lo.m||!x.hi.m)return false;
 if(x.lo.m==UINT64_MAX)return x.hi.m==(U(1)<<63)&&x.hi.e==x.lo.e+1;
 return x.hi.m==x.lo.m+1&&x.hi.e==x.lo.e;
}
static int cmpcut(Scalar a,R x){
 if(!cmpS(x.lo,x.hi))return cmpS(a,x.lo);
 if(cmpS(a,x.lo)<=0)return -1;
 if(cmpS(a,x.hi)>=0)return 1;
 throw std::invalid_argument("actual canonical normalized R32 cut endpoint");
}
static void addcount(U&a,U b=1){a=addU(a,b);}
struct Gain{QI lo=0,hi=0;};
static Gain plus(Gain a,Gain b){addQI(a.lo,b.lo);addQI(a.hi,b.hi);return a;}
static QI minus(QI a,QI b){QI c;if(__builtin_sub_overflow(a,b,&c))throw std::length_error("confidence signed log extent");return c;}
struct CodeBox{uint32_t code;R q;};
struct Cell{uint32_t code;R q;Gain value;};
struct Node{U begin,end,parent=MISSING;uint32_t head=0,prev=0,group=2;bool y=false;};
struct Feature{U parent=MISSING;uint32_t product=0,head=0;unsigned prev=0,group=2;bool y=false,active=false,depends=false;};
struct Tags{
 std::vector<uint8_t> data;U len=0,used=0,n=0;unsigned w=1;bool dense=false;
 U getword(U i)const{U z=0;std::memcpy(&z,data.data()+i*w,w);return z;}
 void setword(U i,U v){std::memcpy(data.data()+i*w,&v,w);}
 void put(U depth,U tag){
  if(depth>=len||tag>maxword(w))throw std::logic_error("actual confidence tag");
  if(dense)setword(depth,tag);
  else{if(n>=used||n&&getword(2*(n-1))>=depth)throw std::logic_error("actual sparse confidence writer order");setword(2*n,depth);setword(2*n+1,tag);++n;}
 }
 U get(U depth)const{
  if(depth>=len)throw std::logic_error("actual confidence prior event depth");
  if(dense)return getword(depth);
  U a=0,b=n;while(a<b){U j=a+(b-a)/2;if(getword(2*j)<depth)a=j+1;else b=j;}
  if(a>=n||getword(2*a)!=depth)throw std::logic_error("actual retained sparse confidence tag");
  return getword(2*a+1);
 }
};
struct Runtime{
 const Input&x;ClockGuard&T;Stats&S0;U cap;
 std::vector<U>mark,used;Tags tags;std::vector<CodeBox>boxes;std::vector<Node>nodes;std::vector<Cell>cells;std::vector<Gain>logr;
 std::vector<frozen_context::LogSlot>empty;frozen_context::Score tele;frozen_context::Log log;
 Gain sum{};
 Runtime(const Input&a,U memory,unsigned bits,ClockGuard&t,Stats&s,bool scoring=true):x(a),T(t),S0(s),cap(memory),log(bits,empty,tele){
  validate();
  if(scoring){
   alloc(mark,x.N/64+(x.N%64!=0));alloc(used,x.docs);alloc(logr,x.nrate);
   std::fill(mark.begin(),mark.end(),0);std::fill(used.begin(),used.end(),0);
   for(U i=1;i<x.nrate;i++){T.check();auto z=log.interval(x.rates[i].value);logr[i]={z.first,z.second};}
  }
  S0.requested=x.N;
 }
 W bytes()const{return sizeof(Runtime)+payload(mark)+payload(used)+payload(tags.data)+payload(boxes)+payload(nodes)+payload(cells)+payload(logr);}
 void check(){T.check();auto z=bytes();room(z,cap);S0.named=checked(z);S0.named_peak=std::max(S0.named_peak,S0.named);}
 template<class V>void ensure(std::vector<V>&v,U n){
  if(n<=v.capacity())return;T.check();W z=bytes();room(z,cap);U old=v.capacity();
  if(n>SIZE_MAX/sizeof(V))throw std::length_error("actual confidence vector extent");
  U maxcap=U((cap-z)/sizeof(V));if(n>maxcap)throw std::length_error("actual confidence simultaneous vector growth");
  U k=std::min(maxcap,std::max(n,old>UINT64_MAX/2?UINT64_MAX:2*old));
  v.reserve(size_t(k));W transient=z+payload(v);room(transient,cap);
  S0.named_peak=std::max(S0.named_peak,checked(transient));check();
 }
 template<class V>void alloc(std::vector<V>&v,U n){ensure(v,n);v.resize(size_t(n));check();}
 bool inside(uint8_t c)const{return (x.mask[c>>6]>>(c&63))&1;}
 bool marked(U i)const{return (mark[i>>6]>>(i&63))&1;}
 uint32_t product(uint32_t b,uint32_t r)const{
  if(b>=x.nold||r>=x.nrop)throw std::invalid_argument("actual decoded old rate ID");
  uint32_t z=NO;
  if(x.product_map)z=x.product_map[U(b)*x.nrop+r];
  else{U k=(U(b)<<32)|r,a=0,h=x.npair;while(a<h){U j=a+(h-a)/2;if(x.product_sparse[j].key<k)a=j+1;else h=j;}
   if(a<x.npair&&x.product_sparse[a].key==k)z=x.product_sparse[a].product;}
  if(z>=x.nproduct)throw std::invalid_argument("actual combined old odds support");return z;
 }
 U hkey(unsigned p,unsigned g,U c)const{return (U(p)*3+g)*(x.ncode+1)+c;}
 uint32_t correction(uint32_t h,unsigned p,unsigned g,U c)const{
  if(!h)return 0;auto&a=x.heads[h];U k=hkey(p,g,c);
  if(!(a.dep&(U(1)<<(p*3+g))))return a.fixed[p*3+g];
  if(a.dense)return x.dense[a.begin+k];
  U a0=a.begin,b=a.end;while(a0<b){U j=a0+(b-a0)/2;if(x.sparse[j].key<k)a0=j+1;else b=j;}
  return a0<a.end&&x.sparse[a0].key==k?x.sparse[a0].rate:0;
 }
 void validate(){
  if(x.N>SIZE_MAX/sizeof(R)||x.N>SIZE_MAX/sizeof(uint32_t)||x.docs>=SIZE_MAX/sizeof(U)||!x.leaves||x.leaves>=NO||
    !x.nold||x.nold>=NO||!x.nrop||x.nrop>=NO||!x.nproduct||x.nproduct>=NO||!x.nrate||x.nrate>=NO||
    x.pulled>1||!x.ncode||x.ncode>=NO||!x.nh||x.nh>=NO||!x.nr||x.nr>=NO||!x.warm||!x.old_warm||
    !aligned(x.off,alignof(U))||!aligned(x.mask,alignof(U))||!aligned(x.old_map,alignof(uint32_t))||
    !aligned(x.recipe,alignof(uint32_t))||!aligned(x.rules,alignof(Rule))||!aligned(x.head_map,alignof(uint32_t))||
    !aligned(x.heads,alignof(Head))||!aligned(x.products,alignof(Rate))||!aligned(x.rates,alignof(Rate))||
    !aligned(x.toff,alignof(U))||!aligned(x.cuts,alignof(Cut))||
    (x.pwidth!=1&&x.pwidth!=2&&x.pwidth!=4&&x.pwidth!=8)||W(x.N)*x.pwidth>SIZE_MAX||x.N>maxword(x.pwidth)-1||
    x.N&&(!x.raw||!aligned(x.q,alignof(R))||!aligned(x.leaf,alignof(uint32_t))||!aligned(x.remote,x.pwidth))||
    x.product_map&&(!aligned(x.product_map,alignof(uint32_t))||W(x.nold)*x.nrop>SIZE_MAX/sizeof(uint32_t))||
    !x.product_map&&(!x.npair||!aligned(x.product_sparse,alignof(Pair)))||
    x.ndense&&!aligned(x.dense,alignof(uint32_t))||x.nsparse&&!aligned(x.sparse,alignof(HCell))||
    x.off[0]||x.off[x.docs]!=x.N||x.toff[0]||x.toff[2*(x.pulled?x.nproduct:1)]!=x.ncut)
   throw std::invalid_argument("actual confidence threshold/source ABI");
  U n=0;for(U j=0;j<4;j++)n+=__builtin_popcountll(x.mask[j]);if(!n||n==256)throw std::invalid_argument("actual proper nontrivial group");
  for(U d=0;d<x.docs;d++){T.check();if(x.off[d]>x.off[d+1])throw std::invalid_argument("actual doc framing");}
  for(U j=0;j<x.nproduct;j++){T.check();validateRate(x.products[j]);}
  for(U j=0;j<x.nrate;j++){T.check();validateRate(x.rates[j]);}if(x.rates[0].sign)throw std::invalid_argument("actual neutral correction ID");
  if(x.product_map){for(U j=0;j<x.nold*x.nrop;j++){T.check();if(x.product_map[j]!=NO&&x.product_map[j]>=x.nproduct)throw std::invalid_argument("actual product map");}}
  else for(U j=0;j<x.npair;j++){T.check();auto p=x.product_sparse[j];if(p.product>=x.nproduct||p.key>>32>=x.nold||uint32_t(p.key)>=x.nrop||j&&x.product_sparse[j-1].key>=p.key)throw std::invalid_argument("actual sparse product map");}
  for(U j=0;j<x.nr;j++){T.check();for(auto r:x.rules[j].rate)if(r>=x.nrop||!j&&r)throw std::invalid_argument("actual underlying ROP rate map");}
  for(U j=0;j<x.leaves;j++){T.check();if(x.old_map[2*j]>=x.nold||x.old_map[2*j+1]>=x.nold||x.recipe[j]>=x.nr||x.head_map[j]>=x.nh||x.head_map[j]&&!x.recipe[j])throw std::invalid_argument("actual decoded public leaf policy");}
  for(U t=0;t<2*(x.pulled?x.nproduct:1);t++){
   T.check();U a=x.toff[t],b=x.toff[t+1];if(b<a||b-a<2||b>x.ncut)throw std::invalid_argument("actual symbolic threshold table extent");
   if(x.cuts[a].value.lo.m||x.cuts[a].value.hi.m||cmpS(x.cuts[b-1].value.lo,one().lo)||cmpS(x.cuts[b-1].value.hi,one().hi))throw std::invalid_argument("actual normalized threshold endpoints");
   for(U j=a;j<b;j++){T.check();auto c=x.cuts[j];auto v=frozen_context::proper(c.value);
    if(!adjacent(v)||c.at>=x.ncode||j+1<b&&c.after>=x.ncode||j+1==b&&c.after!=NO||
       j>a&&cmpS(x.cuts[j-1].value.lo,v.lo)>0||j>a&&cmpS(x.cuts[j-1].value.hi,v.hi)>0)
     throw std::invalid_argument("actual canonical adjacent threshold brackets");
   }
  }
  U H=6*(x.ncode+1);
  for(U j=0;j<x.nh;j++){T.check();auto h=x.heads[j];
   if(h.dep>=64||h.dense>1||h.begin>h.end||h.dense&&(h.end>x.ndense||h.end-h.begin!=H)||!h.dense&&h.end>x.nsparse)
    throw std::invalid_argument("actual confidence head extent");
   for(auto r:h.fixed)if(r>=x.nrate||!j&&r)throw std::invalid_argument("actual fixed confidence rate");
   if(!j&&h.dep)throw std::invalid_argument("actual neutral head");
   if(h.dense)for(U k=h.begin;k<h.end;k++){T.check();if(x.dense[k]>=x.nrate)throw std::invalid_argument("actual dense head rate");}
   else for(U k=h.begin;k<h.end;k++){T.check();auto r=x.sparse[k];if(r.rate>=x.nrate||r.key>=H||k>h.begin&&x.sparse[k-1].key>=r.key)throw std::invalid_argument("actual sparse head rate");}
  }
  check();
 }
 Feature feature(U d,U i){
  U depth=i-x.off[d];uint32_t l=x.leaf[i];if(l>=x.leaves)throw std::invalid_argument("actual prebyte leaf");
  Feature f;f.prev=depth&&inside(x.raw[i-1]);f.y=inside(x.raw[i]);
  U r=readword(x.remote,unsigned(x.pwidth),i),inactive=maxword(unsigned(x.pwidth)),missing=inactive-1;uint32_t recipe=x.recipe[l];
  f.active=depth>=x.warm&&recipe;
  if((r!=inactive)!=f.active)throw std::invalid_argument("actual bound provider recipe coverage");
  uint32_t ri=0;
  if(f.active){
   if(r!=missing){if(r>=i||r<x.off[d])throw std::invalid_argument("actual causal prior parent position");f.parent=r;f.group=inside(x.raw[r]);}
   ri=x.rules[recipe].rate[3*f.prev+f.group];f.head=x.head_map[l];
   f.depends=f.parent!=MISSING&&(x.heads[f.head].dep&(U(1)<<(3*f.prev+f.group)));
  }
  uint32_t b=depth>=x.old_warm?x.old_map[2*l+f.prev]:0;f.product=product(b,ri);return f;
 }
 void mark_uses(){
  for(U d=0;d<x.docs;d++)for(U i=x.off[d];i<x.off[d+1];i++){
   T.check();auto f=feature(d,i);
   if(f.active)addcount(S0.recipe_calls);if(f.head)addcount(S0.head_calls);
   if(f.depends){addcount(S0.dependent_reads);U p=f.parent;if(!marked(p)){mark[p>>6]|=U(1)<<(p&63);addcount(used[d]);addcount(S0.used_writes);}}
  }
 }
 int test(Scalar a,R b){addcount(S0.cut_comps);return cmpcut(a,b);}
 void append_piece(uint32_t c,R q){
  if(cmpS(q.lo,q.hi)>0)throw std::logic_error("actual feasible threshold piece");
  ensure(boxes,boxes.size()+1);boxes.push_back({c,q});addcount(S0.code_pieces);
 }
 void classify(uint32_t p,bool y,R q){
  boxes.clear();addcount(S0.class_queries);U k=2*U(x.pulled?p:0)+y,a=x.toff[k],b=x.toff[k+1];
  // First cut strictly greater than lower endpoint, then previous.
  U l=a,h=b;while(l<h){U j=l+(h-l)/2;if(test(q.lo,x.cuts[j].value)>=0)l=j+1;else h=j;}
  U j=l>a?l-1:a;
  for(;j<b;j++){
   T.check();auto c=x.cuts[j];int low=test(q.lo,c.value),high=test(q.hi,c.value);
   if(high<0)break;
   if(low<=0&&high>=0)append_piece(c.at,kr({maxS(q.lo,c.value.lo),minS(q.hi,c.value.hi)}));
   if(j+1<b&&high>0&&test(q.lo,x.cuts[j+1].value)<0)
    append_piece(c.after,kr({maxS(q.lo,c.value.lo),minS(q.hi,x.cuts[j+1].value.hi)}));
  }
  if(boxes.empty())throw std::logic_error("actual complete confidence interval partition");
  if(boxes.size()>1){
   std::sort(boxes.begin(),boxes.end(),[](auto a,auto b){return a.code<b.code;});U j=0;
   for(auto v:boxes){if(j&&boxes[j-1].code==v.code){auto&u=boxes[j-1].q;u=kr({minS(u.lo,v.q.lo),maxS(u.hi,v.q.hi)});}
    else boxes[j++]=v;}boxes.resize(j);
  }
 }
 R oldmass(uint32_t p,R q){return x.products[p].sign?kr({predict(x.products[p],point(q.lo)).lo,predict(x.products[p],point(q.hi)).hi}):q;}
 Gain reward(uint32_t r,bool y,R q){
  if(!r)return {};addcount(S0.rewards);auto z=log.interval(denom(x.rates[r],q));Gain g=y?logr[r]:Gain{};
  return {minus(g.lo,z.second),minus(g.hi,z.first)};
 }
 void tag_reset(U d){
  tags.len=x.off[d+1]-x.off[d];tags.used=used[d];tags.n=0;tags.dense=tags.len<=W(2)*tags.used;
  W mx=W(x.ncode)+tags.len;if(mx>UINT64_MAX)throw std::length_error("actual confidence tag extent");
  tags.w=1;while(tags.w<8&&mx>maxword(tags.w))tags.w*=2;
  W sz=W(tags.w)*(tags.dense?tags.len:W(2)*tags.used);if(sz>SIZE_MAX)throw std::length_error("actual confidence tag payload");
  alloc(tags.data,U(sz));addcount(tags.dense?S0.dense_docs:S0.sparse_docs);S0.tag_bytes_peak=std::max(S0.tag_bytes_peak,U(sz));
 }
 U new_node(uint32_t p,bool y){
  U a=cells.size(),n=nodes.size();ensure(cells,a+boxes.size());ensure(nodes,n+1);
  for(auto b:boxes)cells.push_back({b.code,x.pulled?oldmass(p,b.q):b.q,{}});
  nodes.push_back({a,U(cells.size()),MISSING,0,0,2,y});addcount(S0.ambiguous_writes);addcount(S0.ambiguous_cells,boxes.size());
  S0.node_peak=std::max(S0.node_peak,U(nodes.size()));S0.cell_peak=std::max(S0.cell_peak,U(cells.size()));return n;
 }
 void evaluate(U d,U i){
  T.check();auto f=feature(d,i);bool write=marked(i);uint32_t r=0;U pn=MISSING;
  if(f.depends){
   U tag=tags.get(f.parent-x.off[d]);if(tag<x.ncode)r=correction(f.head,f.prev,f.group,tag+1);
   else {pn=tag-x.ncode;if(pn>=nodes.size())throw std::logic_error("actual earlier ambiguous confidence node");
    auto a=nodes[pn];r=correction(f.head,f.prev,f.group,U(cells[a.begin].code)+1);
    bool same=true;for(U j=a.begin+1;j<a.end;j++)if(correction(f.head,f.prev,f.group,U(cells[j].code)+1)!=r){same=false;break;}
    if(same)pn=MISSING;
   }
  }else if(f.head)r=correction(f.head,f.prev,f.group,0);
  if(!write&&pn==MISSING&&!r)return;
  R q=frozen_context::proper(x.q[i]);addcount(S0.q_reads);R full=oldmass(f.product,q);U own=MISSING;
  if(write){
   classify(f.product,f.y,x.pulled?q:full);
   if(boxes.size()==1){tags.put(i-x.off[d],boxes[0].code);addcount(S0.certified_writes);}
   else{own=new_node(f.product,f.y);tags.put(i-x.off[d],x.ncode+own);}
  }
  if(own==MISSING){
   if(pn==MISSING)sum=plus(sum,reward(r,f.y,full));
   else{auto a=nodes[pn];for(U j=a.begin;j<a.end;j++){T.check();auto&c=cells[j];
    c.value=plus(c.value,reward(correction(f.head,f.prev,f.group,U(c.code)+1),f.y,full));}}
  }else if(pn==MISSING){
   auto a=nodes[own];for(U j=a.begin;j<a.end;j++){T.check();auto&c=cells[j];c.value=plus(c.value,reward(r,f.y,c.q));}
  }else{
   auto&n=nodes[own];if(pn>=own)throw std::logic_error("actual temporal confidence forest");
   n.parent=pn;n.head=f.head;n.prev=f.prev;n.group=f.group;addcount(S0.ambiguous_edges);
  }
 }
 void close_doc(){
  // Reverse exact min/max sum messages over the finite uncertainty
  // forest. All children have finished before their actual writer.
  for(U k=nodes.size();k;){T.check();const auto n=nodes[--k];
   if(n.parent==MISSING){
    Gain z=cells[n.begin].value;for(U j=n.begin+1;j<n.end;j++){z.lo=std::min(z.lo,cells[j].value.lo);z.hi=std::max(z.hi,cells[j].value.hi);}sum=plus(sum,z);
   }else{
    auto p=nodes[n.parent];for(U a=p.begin;a<p.end;a++){T.check();auto&v=cells[a];
     uint32_t r=correction(n.head,n.prev,n.group,U(v.code)+1);bool first=true;Gain z{};
     for(U b=n.begin;b<n.end;b++){T.check();auto&w=cells[b];auto g=plus(w.value,reward(r,n.y,w.q));addcount(S0.edge_pairs);
      if(first){z=g;first=false;}else{z.lo=std::min(z.lo,g.lo);z.hi=std::max(z.hi,g.hi);}}
     if(first)throw std::logic_error("actual nonempty confidence cell set");v.value=plus(v.value,z);
    }
   }
  }
  nodes.clear();cells.clear();boxes.clear();
 }
 Score run(){
  auto t=Clock::now();mark_uses();S0.mark_seconds=elapsed(t);t=Clock::now();
  for(U d=0;d<x.docs;d++){
   T.check();tag_reset(d);
   for(U i=x.off[d];i<x.off[d+1];i++){evaluate(d,i);addcount(S0.visited);}
   close_doc();addcount(S0.docs);
  }
  T.check();if(S0.certified_writes+S0.ambiguous_writes!=S0.used_writes)throw std::logic_error("actual complete needed confidence writes");
  S0.score_seconds=elapsed(t);S0.log_calls=tele.log_calls;S0.log_hits=tele.log_hits;return {tick(sum.lo),tick(sum.hi)};
 }
};
} // namespace
extern "C" int confidence_threshold_score(const confidence_threshold_native::Input*in,public_odds_native::Score*out,
 uint64_t cap,unsigned bits,double sec,confidence_threshold_native::Stats*stats){
 using namespace confidence_threshold_native;using namespace ncl_online;
 if(!stats)return 1;confidence_threshold_native::Stats S0;auto t=Clock::now();
 try{
  if(!in||!cap||bits<2||bits>55||!confidence_provider::aligned(out,alignof(public_odds_native::Score)))throw std::invalid_argument("actual confidence score ABI");
  confidence_provider::ClockGuard T(sec);confidence_threshold_native::Runtime X(*in,cap,bits,T,S0);S0.validate_seconds=T.elapsed_now();
  auto z=X.run();T.check();*out=z;S0.complete=1;
 }catch(const std::length_error&){S0.reason=2;}catch(const std::bad_alloc&){S0.reason=2;}catch(...){S0.reason=1;}
 S0.seconds=elapsed(t);*stats=S0;return 0;
}

// Same exact selected code compiler for QPC finite reset and public
// confidence acquisition. Ambiguous ID is the reserved maxword;
// complete outer possible set available via actual direct quantizer.
extern "C" int confidence_threshold_classify(const confidence_threshold_native::Input*in,const uint64_t*positions,uint64_t npos,unsigned all,
 void*out,unsigned width,uint64_t cap,double sec,confidence_threshold_native::Stats*stats){
 using namespace confidence_threshold_native;using namespace ncl_online;
 if(!stats)return 1;confidence_threshold_native::Stats S0;auto t=Clock::now();
 try{
  if(!in||!cap||all>1||npos>in->N||all&&npos!=in->N||!all&&npos&&!confidence_provider::aligned(positions,alignof(U))||
    (width!=1&&width!=2&&width!=4)||npos&&!confidence_provider::aligned(out,width)||W(npos)*width>SIZE_MAX||
    in->ncode>confidence_provider::maxword(width))throw std::invalid_argument("actual selected confidence code ABI");
  confidence_provider::ClockGuard T(sec);confidence_threshold_native::Runtime X(*in,cap,2,T,S0,false);
  S0.requested=npos;S0.validate_seconds=T.elapsed_now();auto z=Clock::now();U d=0,last=0,previous_doc=UINT64_MAX;
  for(U j=0;j<npos;j++){
   T.check();U i=all?j:positions[j];if(i>=in->N||j&&i<=last)throw std::invalid_argument("actual sorted selected confidence cuts");last=i;
   while(d<in->docs&&i>=in->off[d+1])++d;if(d>=in->docs||i<in->off[d])throw std::invalid_argument("actual selected doc");
   if(d!=previous_doc){S0.docs=confidence_provider::addU(S0.docs);previous_doc=d;}
   auto f=X.feature(d,i);R p=frozen_context::proper(in->q[i]);S0.q_reads=confidence_provider::addU(S0.q_reads);
   X.classify(f.product,f.y,in->pulled?p:X.oldmass(f.product,p));
   U code=confidence_provider::maxword(width);
   if(X.boxes.size()==1){code=X.boxes[0].code;S0.certified_writes=confidence_provider::addU(S0.certified_writes);}
   else S0.ambiguous_writes=confidence_provider::addU(S0.ambiguous_writes);
   confidence_provider::putword(out,width,j,code);S0.visited=confidence_provider::addU(S0.visited);
  }
  T.check();S0.score_seconds=elapsed(z);S0.complete=1;
 }catch(const std::length_error&){S0.reason=2;}catch(const std::bad_alloc&){S0.reason=2;}catch(...){S0.reason=1;}
 S0.seconds=elapsed(t);*stats=S0;return 0;
}

