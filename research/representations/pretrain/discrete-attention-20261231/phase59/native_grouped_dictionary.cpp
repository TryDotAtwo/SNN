// Exact shared positive-DAG BCA2 evaluator (CPU). No parser or corpus.
// Native common-Q u64/u128/GMP routes; all-use unchanged-child row deltas.
#include "residual_raw_native.cpp"
#include <gmpxx.h>
#include <map>
#include <memory>
#include <numeric>
#include <set>
struct BN{U begin,count;uint32_t kind,pad;}; // 0 leaf,1 product sum,2 sum
struct BT{uint32_t a,b;U m;};
struct BO{uint32_t node,y;U count;};
struct BR{uint32_t a,b,mode,y;U gamma,offset;};
struct BReq{uint32_t node,y;};
struct BPlan{U nodes,terms,observations,small,medium,big,maxbits,maxexp,logical_bytes,Q;};
struct BRun{U full,direct,reused,equal,contractions,node_values,seconds_ns;};
struct BScore{I lo,hi;U correct,total,zero;};
static_assert(sizeof(BN)==24&&sizeof(BT)==16&&sizeof(BO)==16&&sizeof(BR)==32&&sizeof(BReq)==8,"BCA ABI");
static_assert(sizeof(BPlan)==80&&sizeof(BRun)==56&&sizeof(BScore)==40,"BCA stats");
using Z=mpz_class;
static Z bz(U x){Z r;mpz_import(r.get_mpz_t(),1,-1,sizeof(U),0,0,&x);return r;}
static Z bz128(W x){U a[2]={U(x),U(x>>64)};Z r;mpz_import(r.get_mpz_t(),2,-1,sizeof(U),0,0,a);return r;}
static U bbits(const Z&x){return x==0?0:mpz_sizeinbase(x.get_mpz_t(),2);}
template<class T> static T bnum(const Z&x);
template<> U bnum<U>(const Z&x){if(x<0||bbits(x)>64)throw std::overflow_error("word narrow");U out=0;size_t n=0;mpz_export(&out,&n,-1,sizeof(U),0,0,x.get_mpz_t());return out;}
template<> W bnum<W>(const Z&x){if(x<0||bbits(x)>128)throw std::overflow_error("wide narrow");U out[2]={0,0};size_t n=0;mpz_export(out,&n,-1,sizeof(U),0,0,x.get_mpz_t());return W(out[0])+(W(out[1])<<64);}
template<> Z bnum<Z>(const Z&x){return x;}
static Z bpow(U q,U e){if(e>ULONG_MAX)throw std::overflow_error("exponent");Z a=bz(q),r;mpz_pow_ui(r.get_mpz_t(),a.get_mpz_t(),static_cast<unsigned long>(e));return r;}
struct BMeta {Z count,mass;U exp,bits,offset;unsigned route;};
struct BChart {std::vector<U>a;std::vector<W>b;std::vector<Z>c;};
struct BRow{uint32_t a,b,mode,y;U g;std::shared_ptr<const std::vector<U>> payload;};
using BModel=std::map<U,BRow>;
using BP=std::pair<uint32_t,uint32_t>;
struct BRect{uint32_t ao,an,bo,bn;};
static_assert(sizeof(BRect)==16&&sizeof(BP)==8,"pair rectangle ABI");
struct PairPlan{
 std::vector<BP> edges;std::vector<BRect> rect;std::vector<uint32_t> labels;
 U pairs=0,products=0,adds=0,bytes=0;
 bool grouped()const{return !rect.empty();}
};
static PairPlan pairplan(std::vector<BP> p){
 if(p.empty())throw std::domain_error("empty pair group");
 PairPlan best;best.pairs=best.products=p.size();best.adds=p.size()-1;best.bytes=muln(p.size(),sizeof(BP));
 // Exact disjoint row/column neighborhood rectangles. Choose only when
 // logical packed metadata payload AND arithmetic counts weakly improve;
 // no asserted latency or minimum general biclique partition.
 if(p.size()>1)for(int rev=0;rev<2;rev++){
  std::map<uint32_t,std::vector<uint32_t>> neigh;
  for(auto a:p)neigh[rev?a.second:a.first].push_back(rev?a.first:a.second);
  std::map<std::vector<uint32_t>,std::vector<uint32_t>> groups;
  for(auto &a:neigh){std::sort(a.second.begin(),a.second.end());groups[a.second].push_back(a.first);}
  PairPlan q;q.pairs=p.size();q.products=groups.size();q.adds=q.products-1;bool ok=true;
  for(const auto &z:groups){
   const auto&a=rev?z.first:z.second,&b=rev?z.second:z.first;
   if(W(q.labels.size())+a.size()+b.size()>UINT32_MAX){ok=false;break;}
   uint32_t ao=q.labels.size();q.labels.insert(q.labels.end(),a.begin(),a.end());uint32_t bo=q.labels.size();q.labels.insert(q.labels.end(),b.begin(),b.end());
   q.rect.push_back({ao,uint32_t(a.size()),bo,uint32_t(b.size())});q.adds=addn(q.adds,a.size()+b.size()-2);
  }
  if(!ok)continue;q.bytes=addn(muln(q.rect.size(),sizeof(BRect)),muln(q.labels.size(),sizeof(uint32_t)));
  if(q.products<=best.products&&q.adds<=best.adds&&q.bytes<=best.bytes&&
     std::tie(q.products,q.adds,q.bytes)<std::tie(best.products,best.adds,best.bytes))best=std::move(q);
 }
 if(!best.grouped())best.edges=std::move(p);return best;
}
struct BGroup{const BRow* rule;PairPlan p;};
struct BChange{std::vector<U>oldv,newv;PairPlan p;};
struct BGStats{U pairs,groups,rectangle_groups,rectangles,products,adds,pairplan_bytes,
 dense_pairs,dense_unique,dense_payload_bytes,sparse_pairs,sparse_unique,sparse_payload_bytes,sparse_support,delta_pairs,delta_groups,delta_rectangle_groups,delta_products,delta_pairplan_bytes,compile_ns;};
static_assert(sizeof(BGStats)==160,"group stats ABI");
struct BHandle{
 uint32_t C;U G,d,Q;std::vector<U>B;std::vector<BN>N;std::vector<BT>E;std::vector<BO>O;
 std::vector<BMeta>M;std::vector<Z>weight;BChart base,alt;BModel oldmodel,newmodel;
 std::vector<uint8_t>dirty;bool ready=false,available=false;BPlan plan{};BGStats groupstats{};
 BHandle(uint32_t c,U g,const U*b,const BN*n,U J,const BT*e,U R,const BO*o,U H,U cap):C(c),G(g),d(0),Q(0),B(b,b+c),N(n,n+J),E(e,e+R),O(o,o+H){
  if(!C||!G||!J||J>=UINT32_MAX||C>=UINT32_MAX||J>SIZE_MAX/C)throw std::domain_error("header");
  for(U x:B){if(!x)throw std::domain_error("positive base");d=addn(d,x);}Q=muln(d,G);if(!Q)throw std::domain_error("kernel mass");
  M.resize(J);weight.resize(R);dirty.resize(J);
  U sn=0,mn=0,bn=0;W wide_limb=0,meta_limb=0;
  U prev=0;
  for(U j=0;j<J;j++){
   auto n=N[j];if(!n.count||n.begin!=prev||n.begin>R||n.count>R-n.begin||n.kind>2)throw std::domain_error("node terms");
   prev+=n.count;auto &v=M[j];v.exp=0;v.count=0;
   for(U ii=n.begin;ii<prev;ii++){
    auto t=E[ii];if(!t.m)throw std::domain_error("positive multiplicity");Z m=bz(t.m);
    if(n.kind==0){if(t.a>C||t.b!=UINT32_MAX)throw std::domain_error("leaf");v.count+=m;v.exp=std::max(v.exp,U(t.a==C));}
    else if(n.kind==2){if(t.a>=j||t.b!=UINT32_MAX)throw std::domain_error("sum");v.count+=m*M[t.a].count;v.exp=std::max(v.exp,M[t.a].exp);}
    else{if(t.a>=j||t.b>=j)throw std::domain_error("product");v.count+=m*M[t.a].count*M[t.b].count;v.exp=std::max(v.exp,addn(addn(M[t.a].exp,M[t.b].exp),1));}
   }
   v.mass=v.count*bpow(Q,v.exp);v.bits=bbits(v.mass);if(!v.bits)throw std::logic_error("positive mass");
   for(U ii=n.begin;ii<prev;ii++){
    auto t=E[ii];U x=n.kind==0?0:n.kind==2?M[t.a].exp:addn(addn(M[t.a].exp,M[t.b].exp),1);
    weight[ii]=bz(t.m)*bpow(Q,v.exp-x);
    meta_limb+=mpz_size(weight[ii].get_mpz_t())*sizeof(mp_limb_t);
   }
   meta_limb+=(mpz_size(v.count.get_mpz_t())+mpz_size(v.mass.get_mpz_t()))*sizeof(mp_limb_t);
   if(v.bits<=64){v.route=0;v.offset=sn;sn=addn(sn,C);plan.small++;}
   else if(v.bits<=128){v.route=1;v.offset=mn;mn=addn(mn,C);plan.medium++;}
   else{v.route=2;v.offset=bn;bn=addn(bn,C);plan.big++;wide_limb+=W(C)*((v.bits+GMP_NUMB_BITS-1)/GMP_NUMB_BITS)*sizeof(mp_limb_t);}
   plan.maxbits=std::max(plan.maxbits,v.bits);plan.maxexp=std::max(plan.maxexp,v.exp);
  }
  if(prev!=R)throw std::domain_error("unowned terms");
  for(auto o:O)if(o.node>=J||o.y>=C||!o.count)throw std::domain_error("observed class counts");
  W mem=sizeof(BHandle)+W(J)*(sizeof(BN)+sizeof(BMeta)+sizeof(uint8_t))+W(R)*(sizeof(BT)+sizeof(Z))+W(H)*sizeof(BO)+W(C)*sizeof(U)+meta_limb;
  mem+=2*(W(sn)*sizeof(U)+W(mn)*sizeof(W)+W(bn)*sizeof(Z)+wide_limb);
  if(mem>cap||mem>NIL||sn>SIZE_MAX/sizeof(U)||mn>SIZE_MAX/sizeof(W)||bn>SIZE_MAX/sizeof(Z))throw std::length_error("chart payload cap");
  plan.nodes=J;plan.terms=R;plan.observations=H;plan.logical_bytes=U(mem);plan.Q=Q;
  for(BChart *z:{&base,&alt}){
   z->a.resize(sn);z->b.resize(mn);z->c.resize(bn);
   for(auto &v:M)if(v.route==2)for(U i=0;i<C;i++)mpz_realloc2(z->c[v.offset+i].get_mpz_t(),v.bits);
  }
 }
 const BChart& source(uint32_t j,bool candidate)const{return candidate&&dirty[j]?alt:base;}
 template<class T>T value(uint32_t j,uint32_t c,bool candidate)const{
  const auto&v=M[j];const auto&s=source(j,candidate);U i=v.offset+c;
  if constexpr(std::is_same<T,U>::value){if(v.route!=0)throw std::logic_error("route narrow");return s.a[i];}
  if constexpr(std::is_same<T,W>::value){if(v.route==2)throw std::logic_error("route narrow");return v.route==0?W(s.a[i]):s.b[i];}
  if constexpr(std::is_same<T,Z>::value){return v.route==0?bz(s.a[i]):v.route==1?bz128(s.b[i]):s.c[i];}
 }
 template<class T>T* dest(uint32_t j,bool c){
  auto&s=c?alt:base;U i=M[j].offset;
  if constexpr(std::is_same<T,U>::value)return s.a.data()+i;
  if constexpr(std::is_same<T,W>::value)return s.b.data()+i;
  if constexpr(std::is_same<T,Z>::value)return s.c.data()+i;
 }
 std::vector<U> basevec()const{std::vector<U> z(C);for(U y=0;y<C;y++)z[y]=B[y]*G;return z;}
 std::vector<U> rowvec(const BRow&r)const{
  if(r.mode==1)return *r.payload;std::vector<U> z(C);
  for(U y=0;y<C;y++)z[y]=(G-r.g)*B[y];
  if(r.mode==0)z[r.y]+=r.g*d;
  else for(U i=0;i<r.payload->size();i+=2)z[(*r.payload)[i]]+=(*r.payload)[i+1]*d;
  return z;
 }
 BModel rows(const BR*r,U R,const U*z,U ZN)const{
  BModel m;std::set<U> keys;std::map<std::vector<U>,std::shared_ptr<const std::vector<U>>> dictionary;
  const auto def=basevec();
  for(U i=0;i<R;i++){
   const auto &q=r[i];if(q.a>=C||q.b>=C||q.mode>2)throw std::domain_error("row");
   U key=U(q.a)*C+q.b;if(!keys.insert(key).second)throw std::domain_error("duplicate rule");
   std::vector<U> v;BRow a{q.a,q.b,1,0,0,{}};
   if(q.mode==0){
    if(q.y>=C||!q.gamma||q.gamma>=G)throw std::domain_error("spike");
    v.resize(C);for(U y=0;y<C;y++)v[y]=(G-q.gamma)*B[y]+(y==q.y?q.gamma*d:0);
   }else if(q.mode==1){
    if(q.offset>ZN||C>ZN-q.offset)throw std::domain_error("dense offset");v.assign(z+q.offset,z+q.offset+C);U n=0;
    for(U x:v){if(!x)throw std::domain_error("positive dense");n=addn(n,x);}if(n!=Q)throw std::domain_error("dense mass");
   }else{
    U h=q.y;if(h<2||h>=C||!q.gamma||q.gamma>=G||q.offset>ZN||2*h>ZN-q.offset)throw std::domain_error("multi-spike record");
    v.resize(C);for(U y=0;y<C;y++)v[y]=(G-q.gamma)*B[y];U total=0,prev=NIL;
    for(U k=0;k<h;k++){U y=z[q.offset+2*k],x=z[q.offset+2*k+1];
     if(y>=C||!x||(k&&y<=prev))throw std::domain_error("multi-spike support");
     total=addn(total,x);if(total>q.gamma)throw std::domain_error("multi-spike mass");
     v[y]+=x*d;prev=y;}
    if(total!=q.gamma)throw std::domain_error("multi-spike mass");
   }
   if(v==def)continue; // physical CP price still charged by caller
   // Exact sparse law recognition. Minimal ratio K_y/B_y is the
   // base reserve when at least one category receives no atom.
   // Represent in runtime sparsely only if payload/expansions improve.
   std::vector<U> P;U y0=0;
   for(U y=1;y<C;y++)if(W(v[y])*B[y0]<W(v[y0])*B[y])y0=y;
   if(v[y0]%B[y0]==0){
    U u=v[y0]/B[y0];
    if(u>0&&u<G){
     U total=0;bool ok=true;
     for(U y=0;y<C;y++){U x=v[y]-u*B[y];if(x%d){ok=false;break;}
      U k=x/d;if(k){P.push_back(y);P.push_back(k);total=addn(total,k);}}
     if(ok&&total==G-u&&P.size()&&P.size()/2<C){
      U n=P.size()/2;
      if(n==1){a.mode=0;a.y=uint32_t(P[0]);a.g=P[1];}
      else if(P.size()<=C){a.mode=2;a.y=uint32_t(n);a.g=G-u;}
     }
    }
   }
   if(a.mode!=0){
    auto it=dictionary.find(v);
    if(it==dictionary.end()){auto p=std::make_shared<const std::vector<U>>(a.mode==2?P:v);it=dictionary.emplace(v,std::move(p)).first;}
    a.payload=it->second;
   }
   m.emplace(key,std::move(a));
  }return m;
 }
 std::vector<U> rowvec(const BModel&m,U key)const{auto it=m.find(key);return it==m.end()?basevec():rowvec(it->second);}
 std::vector<BGroup> grouped(const BModel&m,BGStats*st=nullptr)const{
  std::map<std::vector<U>,std::pair<const BRow*,std::vector<BP>>> M;
  for(const auto&kv:m){auto &r=kv.second;auto &a=M[rowvec(r)];if(!a.first||r.mode==0)a.first=&r;a.second.emplace_back(r.a,r.b);
   if(st&&r.mode==1)st->dense_pairs++;if(st&&r.mode==2)st->sparse_pairs++;}
  std::vector<BGroup> R;
  for(auto &z:M){auto rule=z.second.first;PairPlan p=pairplan(std::move(z.second.second));
   if(st){st->pairs+=p.pairs;st->groups++;st->rectangle_groups+=p.grouped();st->rectangles+=p.rect.size();st->products+=p.products;st->adds+=p.adds;st->pairplan_bytes+=p.bytes;
    if(rule->mode==1){st->dense_unique++;st->dense_payload_bytes+=muln(C,sizeof(U));}else if(rule->mode==2){st->sparse_unique++;st->sparse_support+=rule->y;st->sparse_payload_bytes+=muln(rule->payload->size(),sizeof(U));}}
   R.push_back({rule,std::move(p)});
  }return R;
 }
 std::vector<BChange> changes(const BModel&m,BGStats*st=nullptr)const{
  std::vector<U>K;for(auto &x:oldmodel)K.push_back(x.first);for(auto &x:m)K.push_back(x.first);
  std::sort(K.begin(),K.end());K.erase(std::unique(K.begin(),K.end()),K.end());
  std::map<std::pair<std::vector<U>,std::vector<U>>,std::vector<BP>> D;
  for(U k:K){auto a=rowvec(oldmodel,k),b=rowvec(m,k);if(a!=b)D[{std::move(a),std::move(b)}].emplace_back(uint32_t(k/C),uint32_t(k%C));}
  std::vector<BChange>R;
  for(auto &g:D){PairPlan p=pairplan(std::move(g.second));if(st){st->delta_pairs+=p.pairs;st->delta_groups++;st->delta_rectangle_groups+=p.grouped();st->delta_products+=p.products;st->delta_pairplan_bytes+=p.bytes;}
   R.push_back({g.first.first,g.first.second,std::move(p)});}
  return R;
 }
 template<class T>T contract(uint32_t j,const PairPlan&p,bool candidate,BRun&st)const{
  T h=0;auto n=N[j];
  if(p.edges.size()==1){auto v=p.edges[0];for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=E[i];T x=value<T>(t.a,v.first,candidate),y=value<T>(t.b,v.second,candidate);st.contractions++;
    if(x!=0&&y!=0)h+=x*y*bnum<T>(weight[i]);
   }return h;}
  for(U i=n.begin;i<n.begin+n.count;i++){
   auto t=E[i];T z=0;
   if(!p.grouped())for(auto v:p.edges){T x=value<T>(t.a,v.first,candidate),y=value<T>(t.b,v.second,candidate);st.contractions++;if(x!=0&&y!=0)z+=x*y;}
   else for(auto r:p.rect){
    T x=0,y=0;for(U k=0;k<r.an;k++)x+=value<T>(t.a,p.labels[r.ao+k],candidate);
    for(U k=0;k<r.bn;k++)y+=value<T>(t.b,p.labels[r.bo+k],candidate);
    st.contractions++;if(x!=0&&y!=0)z+=x*y;
   }
   if(z!=0)h+=z*bnum<T>(weight[i]);
  }return h;
 }
 template<class T>void verify(uint32_t j,const T*z)const{
  T x=0;for(U y=0;y<C;y++){if(z[y]<0)throw std::logic_error("negative output");x+=z[y];}
  if(x!=bnum<T>(M[j].mass))throw std::logic_error("exact structural mass");
 }
 template<class T>void full(uint32_t j,const std::vector<BGroup>&m,bool candidate,BRun&st){
  auto n=N[j];T*z=dest<T>(j,candidate);std::fill(z,z+C,T(0));
  if(n.kind==0){for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=E[i];if(t.a<C)z[t.a]+=bnum<T>(weight[i]);
    else for(U y=0;y<C;y++)z[y]+=T(t.m)*B[y]*G;
   }}
  else if(n.kind==2){for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=E[i];T w=bnum<T>(weight[i]);for(U y=0;y<C;y++)z[y]+=w*value<T>(t.a,y,candidate);
   }}
  else{
   // Fuse all split terms under each sparse row; default total known from
   // exact structural path/tree count. Dense output expansion once per node.
   T mass=bnum<T>(M[j].mass)/d;
   for(const auto &kv:m){const auto&r=*kv.rule;T h=contract<T>(j,kv.p,candidate,st);if(h==0)continue;
    if(r.mode!=1){T q=h*r.g;if(q>mass)throw std::logic_error("spike mass");mass-=q;if(r.mode==0)z[r.y]+=q*d;
     else for(U i=0;i<r.payload->size();i+=2)z[(*r.payload)[i]]+=h*(*r.payload)[i+1]*d;}
    else{T q=h*G;if(q>mass)throw std::logic_error("dense mass");mass-=q;for(U y=0;y<C;y++)z[y]+=h*(*r.payload)[y];}
   }
   for(U y=0;y<C;y++)z[y]+=mass*B[y];
  }
  verify(j,z);st.node_values+=C;
 }
 template<class T>bool direct(uint32_t j,const std::vector<BChange>&R,BRun&st){
  T*z=dest<T>(j,true);const T*a=dest<T>(j,false);bool any=false;
  for(const auto &r:R){T h=contract<T>(j,r.p,false,st);if(h==0)continue;
   if(!any){std::copy(a,a+C,z);any=true;}
   // Sequential old-row removal then new-row addition. Intermediate after
   // each replacement is an actual proper hybrid kernel, bounded by mass.
   for(U y=0;y<C;y++){T old=h*r.oldv[y];if(old>z[y])throw std::logic_error("row delta mass");z[y]-=old;z[y]+=h*r.newv[y];}
  }
  if(!any)return false;verify(j,z);st.node_values+=C;return true;
 }
 template<class T>bool equal(uint32_t j){const T*a=dest<T>(j,false),*b=dest<T>(j,true);return std::equal(a,a+C,b);}
 void eval_full(uint32_t j,const std::vector<BGroup>&m,bool cand,BRun&st){
  switch(M[j].route){case 0:full<U>(j,m,cand,st);break;case 1:full<W>(j,m,cand,st);break;default:full<Z>(j,m,cand,st);}
 }
 bool eval_direct(uint32_t j,const std::vector<BChange>&R,BRun&st){
  switch(M[j].route){case 0:return direct<U>(j,R,st);case 1:return direct<W>(j,R,st);default:return direct<Z>(j,R,st);}
 }
 bool is_equal(uint32_t j){switch(M[j].route){case 0:return equal<U>(j);case 1:return equal<W>(j);default:return equal<Z>(j);}}
 int run(BModel m,bool cand,double sec,BRun&st){
  st={};available=false;auto start=std::chrono::steady_clock::now();
  if(cand&&!ready)return -1;if(!cand&&ready)return -1;
  std::fill(dirty.begin(),dirty.end(),0);groupstats={};auto groups=grouped(m,&groupstats);auto R=cand?changes(m,&groupstats):std::vector<BChange>();
  groupstats.compile_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
  for(uint32_t j=0;j<N.size();j++){
   if(sec>=0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=sec)return 2;
   bool child=false;const auto n=N[j];
   if(cand&&n.kind)for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=E[i];if(dirty[t.a]||(n.kind==1&&dirty[t.b])){child=true;break;}}
   if(!cand||child){eval_full(j,groups,cand,st);st.full++;dirty[j]=cand;}
   else if(n.kind==1&&!R.empty()&&eval_direct(j,R,st)){st.direct++;dirty[j]=1;}
   else st.reused++;
   if(cand&&dirty[j]&&is_equal(j)){dirty[j]=0;st.equal++;}
  }
  st.seconds_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
  if(cand){newmodel=std::move(m);available=true;}
  else{oldmodel=std::move(m);ready=true;}
  return 0;
 }
 void commit(){
  if(!available)throw std::logic_error("no full candidate");
  for(uint32_t j=0;j<N.size();j++)if(dirty[j]){
   auto &v=M[j];U i=v.offset;
   if(v.route==0)std::copy(alt.a.data()+i,alt.a.data()+i+C,base.a.data()+i);
   else if(v.route==1)std::copy(alt.b.data()+i,alt.b.data()+i+C,base.b.data()+i);
   else for(U y=0;y<C;y++)mpz_swap(alt.c[i+y].get_mpz_t(),base.c[i+y].get_mpz_t());
  }
  oldmodel=std::move(newmodel);available=false;std::fill(dirty.begin(),dirty.end(),0);
 }
 template<class T>uint32_t mode0(uint32_t j,bool cand)const{uint32_t best=0;T v=value<T>(j,0,cand);for(uint32_t y=1;y<C;y++){T z=value<T>(j,y,cand);if(z>v){best=y;v=std::move(z);}}return best;}
 uint32_t mode(uint32_t j,bool cand)const{switch(M[j].route){case 0:return mode0<U>(j,cand);case 1:return mode0<W>(j,cand);default:return mode0<Z>(j,cand);}}
 Z get(uint32_t j,uint32_t y,bool cand)const{
  if(j>=M.size()||y>C||!ready||(cand&&!available))throw std::domain_error("unavailable vector");
  return y==C?M[j].mass:value<Z>(j,y,cand);
 }
};
extern "C" void* bca_create(uint32_t C,U G,const U*B,const BN*N,U J,const BT*E,U R,const BO*O,U H,U cap,BPlan*p,int*status)noexcept{
 try{if(!status||!p||!B||!N||!E||!O||!H||!R||!J||!C)return nullptr;*status=-1;
  auto h=std::make_unique<BHandle>(C,G,B,N,J,E,R,O,H,cap);*p=h->plan;*status=0;return h.release();
 }catch(const std::length_error&){*status=2;}catch(const std::bad_alloc&){*status=-2;}catch(...){*status=-3;}return nullptr;
}
extern "C" void bca_free(void*h)noexcept{delete static_cast<BHandle*>(h);}
extern "C" int bca_run(void*h,const BR*R,U N,const U*T,U TN,int cand,double sec,BRun*s)noexcept{
 try{if(!h||(!R&&N)||(!T&&TN)||!s)return -1;auto&b=*static_cast<BHandle*>(h);if(cand)b.available=false;return b.run(b.rows(R,N,T,TN),cand!=0,sec,*s);}
 catch(const std::bad_alloc&){return -2;}catch(...){return -3;}
}
extern "C" int bca_commit(void*h)noexcept{try{if(!h)return -1;static_cast<BHandle*>(h)->commit();return 0;}catch(...){return -3;}}
extern "C" int bca_export(void*h,const BReq*r,U N,int cand,void*out,U cap,U*off,U*need)noexcept{
 try{if(!h||(!r&&N)||!off||!need)return -1;auto&b=*static_cast<BHandle*>(h);U z=0;off[0]=0;
  for(U i=0;i<N;i++){Z x=b.get(r[i].node,r[i].y,cand!=0);U n=(bbits(x)+7)/8;U end=addn(z,n);if(out){if(end>cap)return 2;size_t q=0;mpz_export(static_cast<uint8_t*>(out)+z,&q,-1,1,0,0,x.get_mpz_t());if(q!=n)throw std::logic_error("export");}
   z=end;off[i+1]=z;}*need=z;return 0;
 }catch(...){return -3;}
}
static void blog(const Z&x,const LogABI&T,S &lo,S &hi){
 U b=bbits(x);if(!b)throw std::domain_error("zero log");
 U shift=b>63?b-63:0;Z a;mpz_tdiv_q_2exp(a.get_mpz_t(),x.get_mpz_t(),shift);
 U m=bnum<U>(a);I l,u;logword(m,T,l,u);lo=S(l)+(S(shift)<<T.r);
 if(shift&&!mpz_divisible_2exp_p(x.get_mpz_t(),shift)){I v;logword(m+1,T,v,u);}
 hi=S(u)+(S(shift)<<T.r);
}
static void blog(U x,const LogABI&T,S&lo,S&hi){I a,b;logword(x,T,a,b);lo=a;hi=b;}
static void blog(W x,const LogABI&T,S&lo,S&hi){
 if(x<=NIL){blog(U(x),T,lo,hi);return;}
 U h=U(x>>64);U b=128-__builtin_clzll(h),s=b-63;U m=U(x>>s);I a,z;
 logword(m,T,a,z);lo=S(a)+(S(s)<<T.r);
 if(x!=(W(m)<<s)){I v;logword(m+1,T,v,z);}
 hi=S(z)+(S(s)<<T.r);
}
template<class T>static bool bscoreterm(BHandle&b,const BO&o,bool cand,bool rel,const LogABI&tab,S&l,S&u){
 T p=b.value<T>(o.node,o.y,cand),q=rel?b.value<T>(o.node,o.y,false):bnum<T>(b.M[o.node].mass);
 if(p==0||q==0)return false;if(p==q)return true;
 S a,A,z,Z0;blog(p,tab,a,A);blog(q,tab,z,Z0);l+=S(o.count)*(a-Z0);u+=S(o.count)*(A-z);return true;
}
extern "C" int bca_score(void*h,int cand,int relative,I fee,const LogABI*T,BScore*out)noexcept{
 try{if(!h||!T||!out||T->r>=63)return -1;auto&b=*static_cast<BHandle*>(h);
  if(!b.ready||(cand&&!b.available)||(relative&&!cand))return -1;*out={};U scale=U(1)<<T->r,total=0;
  for(const auto&o:b.O)total=addn(total,o.count);
  // Prove signed score/intermediate range before products (valid log-table ABI).
  W bound=W(total)*(W(b.plan.maxbits)+2),cost=W(8)*(fee<0?W(-S(fee)):W(fee));
  if(bound>LIM/scale||cost>W(LIM/scale)-bound)return 4;
  S l=-S(8)*fee*scale,u=l;uint32_t last=UINT32_MAX,best=0;
  for(const auto&o:b.O){
   if(o.node!=last){best=b.mode(o.node,cand!=0);last=o.node;}
   out->total=addn(out->total,o.count);if(o.y==best)out->correct=addn(out->correct,o.count);
   bool ok;switch(b.M[o.node].route){case 0:ok=bscoreterm<U>(b,o,cand,relative,*T,l,u);break;case 1:ok=bscoreterm<W>(b,o,cand,relative,*T,l,u);break;default:ok=bscoreterm<Z>(b,o,cand,relative,*T,l,u);}
   if(!ok)out->zero=addn(out->zero,o.count);
  }
  if(out->zero)return 3;out->lo=signed128(l);out->hi=signed128(u);return 0;
 }catch(...){return -3;}
}

extern "C" int bca_map(void*h,int cand,U*correct,U*total)noexcept{
 try{if(!h||!correct||!total)return -1;auto&b=*static_cast<BHandle*>(h);
  if(!b.ready||(cand&&!b.available))return -1;*correct=*total=0;uint32_t last=UINT32_MAX,best=0;
  for(const auto&o:b.O){if(o.node!=last){best=b.mode(o.node,cand!=0);last=o.node;}
   *total=addn(*total,o.count);if(o.y==best)*correct=addn(*correct,o.count);}
  return 0;}catch(...){return -3;}
}

extern "C" int bca_group_stats(void*h,BGStats*out)noexcept{if(!h||!out)return -1;*out=static_cast<BHandle*>(h)->groupstats;return 0;}

