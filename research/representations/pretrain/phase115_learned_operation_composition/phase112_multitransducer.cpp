// Multi-cell identity-default DIRECT causal transformer (new extra arm).
// Reuse phase111 old DGR Source, exact directed R arithmetic, Term ABI.
// Required nonidentity map groups + per-use forbidden/full symbol masks.
#include "phase111_transducer.cpp"
#include <map>
#include <string>
namespace multitransducer {
using transducer::Source;using transducer::Term;using transducer::Debit;using transducer::Score;using dynamic_provider::missing;using neutral_lift::divide;using dynamic_provider::maxR;
using Mask=std::array<U,4>;
static_assert(sizeof(U)==8,"symbol mask ABI");
static void bit(Mask&a,unsigned c){a[c>>6]|=U(1)<<(c&63);}
static bool intersect(const Mask&a,const Mask&b){for(unsigned i=0;i<4;i++)if(a[i]&b[i])return true;return false;}
static bool excess(const Mask&a,const Mask&b){for(unsigned i=0;i<4;i++)if(a[i]&~b[i])return true;return false;}
struct Record{Term term;Mask forbidden,full;};
struct MaskDebit{Mask full;Debit debit;};
struct Prep{U docs,events,available,complete_terms,strict_terms,groups,debits,named;double seconds;};
struct Query{R D,cheap_bound;Debit debit;U terms,groups,group_visits,mask_visits,route;};
struct Table{
 std::array<uint8_t,256>dest;Mask changed{};std::string req;
 Table(const uint8_t*p,U n){
  if((n&&!p)||n%2||n>512)throw std::invalid_argument("TMG1 pair payload");
  for(unsigned i=0;i<256;i++)dest[i]=uint8_t(i);
  int last=-1;for(U i=0;i<n;i+=2){
   unsigned a=p[i],b=p[i+1];if(int(a)<=last||a==b)throw std::invalid_argument("TMG1 canonical pairs");
   last=a;dest[a]=uint8_t(b);bit(changed,a);
  }
  if(n)req.assign(reinterpret_cast<const char*>(p),size_t(n));
 }
 bool contains(const std::string&s)const{
  for(size_t i=0;i<s.size();i+=2)if(dest[uint8_t(s[i])]!=uint8_t(s[i+1]))return false;return true;
 }
 bool match(const Record&r)const{return intersect(changed,r.full)&&!intersect(changed,r.forbidden);}
};
struct Group{std::vector<Record>records;R bound=one();};
using Groups=std::map<std::string,Group>;
struct Handle{
 Source S;Groups groups;std::map<Mask,Debit>debits;std::vector<const Groups::value_type*>index;
 W rec_capacity=0,keys=0,req_pairs=0;U mem;Prep st{};
 Handle(frozen_context::Model&m,const uint8_t*x,U N,U p,U u,U v,U a,U b,U memory,double sec):
 S(m,x,N,p,u,v,a,b,memory,sec),mem(memory){
  if(N>=missing)throw std::length_error("TMG1 global index");
 }
 // Named vector capacity and key/debit logical payload; allocator nodes
 // and source/transient scratch not a hard RSS bound.
 W named()const{return S.named()+keys+W(groups.size())*sizeof(Groups::value_type)+rec_capacity*sizeof(Record)+W(index.capacity())*sizeof(void*)+W(debits.size())*sizeof(std::pair<const Mask,Debit>);}
 void check(W extra=0)const{if(named()+extra>mem)throw std::length_error("TMG1 named cap");}
 void push(const std::string&req,const Record&r){
  auto it=groups.find(req);
  if(it==groups.end()){
   check(sizeof(Groups::value_type)+req.size());
   it=groups.emplace(req,Group{}).first;keys+=it->first.capacity()+1;req_pairs+=req.size()/2;check();
  }
  auto&G=it->second;auto&v=G.records;
  if(v.size()==v.capacity()){
   U before=v.capacity();W want=before?W(before)*2:1;
   if(want>SIZE_MAX/sizeof(Record))throw std::length_error("TMG1 record size");
   check(want*sizeof(Record));v.reserve(size_t(want));rec_capacity+=v.capacity()-before;check();
  }
  v.push_back(r);G.bound=kt(G.bound,maxR(one(),r.term.doob));
 }
 Term make(U i,U l){
  U j=i+l;R inv=divide(one(),S.X.probability(S.X.states[i],S.off+i,l));
  R oldpath=divide(S.G[j],S.G[i]),p=divide(kt(S.g[i],kt(oldpath,S.f[j])),S.f[0]);
  R r=divide(km(inv,S.den),kt(S.Z[i],oldpath)),doob=divide(kt(inv,S.f[j]),S.f[i]);
  return Term{S.off+i,S.off+j,p,r,doob};
 }
 void doc(U a,U b){
  S.build(a,b,true);check();U L=S.L;
  for(U i=0;i<L;i++){
   if((i&2047)==0)S.X.r.check();UI j=S.donor[i];if(j==missing)continue;
   U len=S.X.ev[i].length,seen=std::min<U>(len,L-i);++st.available;
   auto w=S.raw+j;auto y=S.raw+a+i;Mask full{},forbidden{};
   for(U k=0;k<len;k++)bit(full,w[k]);
   auto di=debits.find(full);if(di==debits.end()){check(sizeof(std::pair<const Mask,Debit>));di=debits.emplace(full,Debit{}).first;}
   R M=divide(kt(S.g[i],S.f[i]),S.f[0]),E=divide(km(M,S.den),S.Z[i]);
   di->second.M=kp(di->second.M,M);di->second.E=kp(di->second.E,E);++di->second.opportunities;
   std::array<int16_t,256>map;map.fill(-1);bool ok=true;
   for(U k=0;k<seen;k++){unsigned c=w[k],t=y[k];if(map[c]>=0&&map[c]!=t){ok=false;break;}map[c]=int16_t(t);}
   if(!ok)continue;
   std::string req;for(unsigned c=0;c<256;c++)if(map[c]>=0){
    if(map[c]==c)bit(forbidden,c);
    else{req.push_back(char(uint8_t(c)));req.push_back(char(uint8_t(map[c])));}
   }
   if(req.empty()&&!excess(full,forbidden))continue; // no changed compatible output
   push(req,Record{make(i,seen),forbidden,full});
   if(seen<len)++st.strict_terms;else ++st.complete_terms;
  }
  check();st.named=std::max(st.named,U(named()));++st.docs;st.events+=L;
 }
 void finish(){check(W(groups.size())*sizeof(void*));index.reserve(groups.size());for(auto&kv:groups)index.push_back(&kv);check();st.groups=groups.size();st.debits=debits.size();st.named=std::max(st.named,U(named()));}
 // Actual subset lookup vs scan named comparison proxy. No fixed k cutoff
 // except overflow-safe 2^k representation. Worst key comparisons
 // red-black map length bounded by 2 ceil(log2(G+1)), key <= k pairs.
 template<class F> void visit(const Table&t,Query&q,F&&f)const{
  U k=t.req.size()/2,G=groups.size(),h=0;for(U n=G;n;n>>=1)++h;
  W scan=W(G)+req_pairs;
  bool sub=k<64&&W(U(1)<<k)*(W(k)+W(2*h+1)*(2*k+1))<scan;
  q.route=sub?1:0;
  if(sub){
   U N=U(1)<<k;
   for(U m=0;m<N;m++){
    std::string s;for(U j=0;j<k;j++)if(m>>j&1){s.push_back(t.req[2*j]);s.push_back(t.req[2*j+1]);}
    ++q.group_visits;auto it=groups.find(s);if(it!=groups.end()){++q.groups;f(it->second);}
   }
  }else for(auto&kv:groups){++q.group_visits;if(t.contains(kv.first)){++q.groups;f(kv.second);}}
 }
 Query bound(const Table&t)const{
  Query q{};q.cheap_bound=one();visit(t,q,[&](auto&G){q.cheap_bound=kt(q.cheap_bound,G.bound);});return q;
 }
 Query query(const Table&t,Term*out,U n,bool emit)const{
  Query q{};q.cheap_bound=one();
  visit(t,q,[&](auto&G){q.cheap_bound=kt(q.cheap_bound,G.bound);for(auto&r:G.records)if(t.match(r)){
   q.D=kp(q.D,kt(r.term.probability,r.term.ratio));
   if(emit){if(q.terms>=n||!out)throw std::invalid_argument("TMG1 term extent");out[q.terms]=r.term;}
   ++q.terms;
  }});
  for(auto&kv:debits){++q.mask_visits;if(intersect(t.changed,kv.first)){
   q.debit.M=kp(q.debit.M,kv.second.M);q.debit.E=kp(q.debit.E,kv.second.E);q.debit.opportunities+=kv.second.opportunities;
  }}
  if(emit){if(q.terms!=n)throw std::invalid_argument("TMG1 term count");if(n)std::sort(out,out+n,[](const Term&a,const Term&b){return a.start<b.start;});}
  return q;
 }
};
extern "C" void* multitransducer_prepare(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,U mem,double seconds,Prep*out,int*rc)noexcept{
 try{if(!model||!out||!rc||!off||!docs||off[0]||off[docs]!=n)throw std::invalid_argument("TMG1 packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("TMG1 offsets");
  auto h=std::make_unique<Handle>(*static_cast<frozen_context::Model*>(model),static_cast<const uint8_t*>(raw0),n,prog,wn,wd,dn,dd,mem,seconds);
  for(U d=0;d<docs;d++){h->S.X.r.check();h->doc(off[d],off[d+1]);}h->finish();h->st.seconds=elapsed(h->S.X.r.start);*out=h->st;*rc=0;return h.release();
 }catch(const std::exception&e){fprintf(stderr,"TMG1 prepare: %s\n",e.what());if(rc)*rc=2;return nullptr;}catch(...){if(rc)*rc=3;return nullptr;}
}
extern "C" void multitransducer_free(void*p)noexcept{delete static_cast<Handle*>(p);}
extern "C" U multitransducer_groups(void*p)noexcept{return p?static_cast<Handle*>(p)->index.size():0;}
extern "C" U multitransducer_debit_count(void*p)noexcept{return p?static_cast<Handle*>(p)->debits.size():0;}
extern "C" int multitransducer_group_info(void*p,U g,U*req_bytes,U*records,R*bound)noexcept{
 try{auto&h=*static_cast<Handle*>(p);auto&kv=*h.index.at(g);if(!req_bytes||!records||!bound)return 2;*req_bytes=kv.first.size();*records=kv.second.records.size();*bound=kv.second.bound;return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_group(void*p,U g,uint8_t*req,U req_bytes,Record*out,U records)noexcept{
 try{auto&h=*static_cast<Handle*>(p);auto&kv=*h.index.at(g);if(req_bytes!=kv.first.size()||records!=kv.second.records.size()||(req_bytes&&!req)||(records&&!out))return 2;if(req_bytes)std::memcpy(req,kv.first.data(),req_bytes);if(records)std::copy(kv.second.records.begin(),kv.second.records.end(),out);return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_debits(void*p,MaskDebit*out,U n)noexcept{
 try{auto&h=*static_cast<Handle*>(p);if(n!=h.debits.size()||(n&&!out))return 2;for(auto&kv:h.debits)*out++=MaskDebit{kv.first,kv.second};return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_bound(void*p,const uint8_t*map,U bytes,Query*out)noexcept{
 try{if(!p||!out)return 2;*out=static_cast<Handle*>(p)->bound(Table(map,bytes));return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_query(void*p,const uint8_t*map,U bytes,Query*out)noexcept{
 try{if(!p||!out)return 2;*out=static_cast<Handle*>(p)->query(Table(map,bytes),nullptr,0,false);return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_terms(void*p,const uint8_t*map,U bytes,Term*out,U n)noexcept{
 try{if(!p)return 2;static_cast<Handle*>(p)->query(Table(map,bytes),out,n,true);return 0;}catch(...){return 2;}
}
extern "C" int multitransducer_score(void*model,const void*raw0,U n,const U*off,U docs,U prog,U wn,U wd,U dn,U dd,const uint8_t*map,U bytes,U tn,U td,I fee,U mem,double seconds,Score*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!td||n>=missing)throw std::invalid_argument("TMG1 score packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("TMG1 score offsets");
  Table T(map,bytes);auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
  Source S(m,raw,n,prog,wn,wd,dn,dd,mem,seconds);if(td>~W(0)/S.den||tn>~W(0)/S.den)throw std::length_error("TMG1 common coefficient");
  Score st{};R total=one();std::vector<R>f;
  for(U d=0;d<docs;d++){S.X.r.check();S.build(off[d],off[d+1],false);U L=S.L;f.assign(L+1,R{});f[L]=one();
   for(U i=L;i;){--i;if((i&4095)==0)S.X.r.check();R Z=km(S.Z[i],td),z=km(f[i+1],S.den*td);
    auto&e=S.X.ev[i];if(S.arc[i].lo.m)z=kp(z,km(kt(S.arc[i],i+e.length<=L?f[i+e.length]:one()),td));
    UI j=S.donor[i];if(j!=missing&&tn){
     U l=std::min<U>(e.length,L-i);bool changed=false,good=true;
     for(U k=0;k<e.length;k++){unsigned c=raw[j+k],b=T.dest[c];changed|=b!=c;if(k<l&&b!=raw[S.off+i+k])good=false;}
     if(changed){++st.available;Z=kp(Z,ki(S.den*tn));if(good){R inv=divide(one(),S.X.probability(S.X.states[i],S.off+i,l)),v=km(inv,S.den*tn);if(l==e.length){++st.complete;v=kt(v,f[i+l]);}else ++st.strict;z=kp(z,v);}}
    }f[i]=divide(z,Z);
   }total=kt(total,f[0]);W named=S.named()+W(f.capacity())*sizeof(R);if(named>mem)throw std::length_error("TMG1 score cap");st.named=std::max(st.named,U(named));++st.docs;st.events+=L;
  }st.relative=st.paid=total;for(auto*p:{&st.paid.lo,&st.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("TMG1 fee");p->e=I(e);}
  st.seconds=elapsed(S.X.r.start);*out=st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"TMG1 score: %s\n",e.what());return 2;}catch(...){return 3;}
}
}

