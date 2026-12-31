// Exact keyed last-write associative memory. Sparse positive affine
// common-law chart, with actual-source work/cap-selected dense fallback.
#include "phase106_keyed_slot.cpp"
namespace keyed_slot {
struct Aff{R a,b;};
static Aff identity(){return {one(),R{}};}
static Aff compose(Aff f,Aff g){return {kt(f.a,g.a),kp(f.b,kt(f.a,g.b))};}
struct Exception{U pos;R value;};
struct KScore{R relative,paid;U docs,events,states,max_states,active,exceptions,sparse_docs,dense_docs,affine_queries,affine_compositions,read_terms,write_terms,strict_terms,named;double seconds;};
class Chart{
 public:
 Ledger&X;U a,b,L,H,mode;W den,wu,ru;std::vector<KEntry>entry;std::vector<UI>wa;
 std::vector<std::vector<UI>>bucket;std::vector<std::vector<Exception>>ex;
 std::vector<Aff>tree;std::vector<R>ring;U P=1;KScore&st;U mem;W fixed=0;
 Chart(Ledger&x,U aa,U bb,U md,W d,W w,W r,KScore&s,U memory):X(x),a(aa),b(bb),L(b-a),mode(md),den(d),wu(w),ru(r),st(s),mem(memory){
  X.prepare(a,b,false,false);entry.push_back({{0,0,0},0,0});wa.assign(L,missing);std::map<std::pair<UI,UI>,UI>ids;
  for(U i=0;i<L;i++){UI v=X.word_at[i];if(v==missing)continue;UI s=X.D.states[i],row=X.D.r.m.N[s].emit;
   auto key=std::make_pair(s,v);auto it=ids.find(key);if(it==ids.end()){UI j=entry.size();ids.emplace(key,j);entry.push_back({X.words[v],s,row});wa[i]=j;}else wa[i]=it->second;}
  H=entry.size();bucket.resize(mode?X.D.r.m.F.size():X.D.r.m.N.size());for(UI v=1;v<H;v++){auto&e=entry[v];bucket[mode?e.row:e.full].push_back(v);}
  fixed=W(X.st.named)+W(entry.capacity())*sizeof(KEntry)+W(wa.capacity())*sizeof(UI)+W(bucket.capacity())*sizeof(std::vector<UI>);
  for(auto&v:bucket)fixed+=W(v.capacity())*sizeof(UI);
  if(fixed>mem)throw std::length_error("keyed chart fixed payload");st.states+=H;st.max_states=std::max(st.max_states,H);
 }
 UI query_key(U i){UI s=X.D.states[i];return mode?X.D.r.m.N[s].emit:s;}
 Aff range(U l,U r){
  Aff left=identity(),right=identity();for(U x=l+P,y=r+P;x<y;x>>=1,y>>=1){
   if(x&1){left=compose(left,tree[x++]);++st.affine_compositions;}
   if(y&1){right=compose(tree[--y],right);++st.affine_compositions;}
  }++st.affine_compositions;return compose(left,right);
 }
 R ask(UI v,U j){
  ++st.affine_queries;if(j==L)return one();auto &q=ex[v];U lo=0,hi=q.size();
  while(lo<hi){U m=(lo+hi)/2;if(q[m].pos>=j)lo=m+1;else hi=m;}
  U e=lo?q[lo-1].pos:L;R y=lo?q[lo-1].value:one();
  if(e==j)return y;Aff t=range(j,e);return kp(t.b,kt(t.a,y));
 }
 void set(U i,Aff f){U q=P+i;tree[q]=f;while(q>1&&!(q&1)){q>>=1;tree[q]=compose(tree[q<<1],tree[(q<<1)|1]);++st.affine_compositions;}}
 template<class Q>R write(U i,Q query){
  auto&e=X.D.ev[i];if(!e.compatible.lo.m)return {};
  R q=km(e.compatible,wu);++st.write_terms;
  if(i+e.length<=L){if(wa[i]==missing)throw std::logic_error("keyed complete writer");return kt(q,query(wa[i],i+e.length));}
  ++st.strict_terms;return q;
 }
 template<class Q>R read(UI v,U i,Q query,R&Z){
  auto&w=entry[v].word;UI s=X.D.states[i];R expected=X.D.probability(s,w.source,w.len);Z=kp(Z,km(expected,ru));U l=std::min<U>(w.len,L-i);
  if(std::memcmp(X.raw+w.source,X.raw+a+i,l))return {};
  ++st.read_terms;R c=l==w.len?one():X.D.probability(X.D.states[L],w.source+l,w.len-l),p=km(c,ru);
  if(l==w.len)return kt(p,query(v,i+l));++st.strict_terms;return p;
 }
 R sparse(U active){
  while(P<std::max<U>(1,L)){if(P>UINT64_MAX/2)throw std::length_error("keyed tree width");P*=2;}
  W need=fixed+W(2)*P*sizeof(Aff)+W(H)*sizeof(std::vector<Exception>)+W(active)*2*sizeof(Exception);
  if(need>mem)throw std::length_error("keyed sparse cap");
  tree.assign(2*P,identity());ex.resize(H);
  auto query=[&](UI v,U j){return ask(v,j);};
  for(U i=L;i;){--i;if((i&1023)==0)X.D.r.check();R Z0=kp(ki(den),km(X.D.ev[i].expected,wu)),wr=write(i,query);
   if(ru)for(UI v:bucket[query_key(i)]){R Z=Z0,z=kp(km(query(v,i+1),den),wr);z=kp(z,read(v,i,query,Z));ex[v].push_back({i,divide(z,Z)});++st.exceptions;}
   set(i,{divide(ki(den),Z0),divide(wr,Z0)});
  }
  W actual=fixed+W(tree.capacity())*sizeof(Aff)+W(ex.capacity())*sizeof(std::vector<Exception>);for(auto&v:ex)actual+=W(v.capacity())*sizeof(Exception);
  if(actual>mem)throw std::length_error("keyed sparse actual cap");st.named=std::max(st.named,U(actual));++st.sparse_docs;return ask(0,0);
 }
 R dense(){
  U K=std::min<U>(L,X.D.r.m.st.maxdepth)+1;if(fixed+W(K)*H*sizeof(R)>mem)throw std::length_error("keyed dense cap");
  ring.assign(K*H,R{});std::fill_n(ring.begin()+U(L%K)*H,H,one());
  auto query=[&](UI v,U j){return ring[U(j%K)*H+v];};
  for(U i=L;i;){--i;if((i&1023)==0)X.D.r.check();R Z0=kp(ki(den),km(X.D.ev[i].expected,wu)),wr=write(i,query);UI k=query_key(i);
   for(UI v=0;v<H;v++){R Z=Z0,z=kp(km(query(v,i+1),den),wr);
    if(v&&ru&&(mode?entry[v].row:entry[v].full)==k)z=kp(z,read(v,i,query,Z));ring[U(i%K)*H+v]=divide(z,Z);}
  }
  W actual=fixed+W(ring.capacity())*sizeof(R);if(actual>mem)throw std::length_error("keyed dense actual");st.named=std::max(st.named,U(actual));++st.dense_docs;return ring[0];
 }
 R run(int route){
  U active=0,writes=0;for(U i=0;i<L;i++){if(ru)active+=bucket[query_key(i)].size();writes+=X.D.ev[i].compatible.lo.m!=0;}
  st.active+=active;U lg=0,P0=1;while(P0<std::max<U>(1,L)){++lg;P0*=2;}
  W sparse_work=W(L)+W(2)*active+W(2*active+writes+1)*(2*lg+1),dense_work=W(L)*H;
  W sparse_need=fixed+W(2)*P0*sizeof(Aff)+W(H)*sizeof(std::vector<Exception>)+W(active)*2*sizeof(Exception),dense_need=fixed+W(std::min<U>(L,X.D.r.m.st.maxdepth)+1)*H*sizeof(R);
  if(route==1||(route==0&&(dense_need>mem||(sparse_need<=mem&&sparse_work<dense_work))))return sparse(active);
  return dense();
 }
};
extern "C" int keyed_slot_score(void*model,const void*raw0,U n,const U*off,U docs,U program,U writer_num,U writer_den,U mode,U reader_num,U reader_den,I fee,U mem,double seconds,int route,KScore*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!writer_den||!reader_den||!writer_num||mode>1||route<0||route>2)throw std::invalid_argument("keyed score packet");
  for(U j=0;j<docs;j++)if(off[j]>off[j+1]||off[j+1]>n)throw std::invalid_argument("keyed score offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);Ledger X(m,static_cast<const uint8_t*>(raw0),n,program,writer_num,writer_den,mem,seconds);
  W den=W(writer_den)*reader_den,wu=W(writer_num)*reader_den,ru=W(reader_num)*writer_den;KScore s{};R total=one();
  for(U d=0;d<docs;d++){X.D.r.check();Chart C(X,off[d],off[d+1],mode,den,wu,ru,s,mem);total=kt(total,C.run(route));++s.docs;s.events+=off[d+1]-off[d];}
  s.relative=s.paid=total;for(auto*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("keyed fee");p->e=I(e);}
  s.seconds=elapsed(X.D.r.start);*out=s;return 0;
 }catch(const std::exception&e){fprintf(stderr,"keyed score: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
