// Native exact typed positive block runtime; x86_64/GMP reference.
#include "physical_stream.cpp"
#include <gmpxx.h>
#include <set>
#include <sstream>
#include <functional>
using Z=mpz_class;using Q=mpq_class;
static Z zu(U64 x){static_assert(sizeof(unsigned long)==8);return Z((unsigned long)x);}
static Q qr(const Z&a,const Z&b){require(b>0,"denominator");Q x(a,b);x.canonicalize();return x;}
static size_t bits(const Z&z){return z==0?0:mpz_sizeinbase(z.get_mpz_t(),2);}
static size_t limb(const Z&z){return size_t(z.get_mpz_t()->_mp_alloc)*sizeof(mp_limb_t);}
struct Read{
 const U8*p;size_t n,i=0;
 U8 u8(){require(i<n,"truncated");return p[i++];}
 U32 u32(){U32 z=0;for(int k=0;k<4;k++)z|=U32(u8())<<(8*k);return z;}
 U64 u64(){U64 z=0;for(int k=0;k<8;k++)z|=U64(u8())<<(8*k);return z;}
 Z big(){U32 z=u32();require(z<=n-i,"big int");Z v;mpz_import(v.get_mpz_t(),z,-1,1,0,0,p+i);i+=z;return v;}
 Q rat(){Z a=big(),b=big();return qr(a,b);}
 void end(){require(i==n,"trailing wire");}
};
struct GEdge{U32 i,j;Z w;};
struct NG{
 U32 n;U8 marker;bool rev;Z D,Vden;std::vector<Z>e,V;std::array<int,256> ids;
 std::vector<std::vector<GEdge>> by;size_t edges=0,bytes=0;
 NG(Read&r){
  n=r.u32();require(n>0,"graph states");marker=r.u8();rev=r.u8();D=r.big();Vden=r.big();require(D>0&&Vden>0,"graph denominators");
  e.reserve(n);V.reserve(n);for(U32 i=0;i<n;i++)e.push_back(r.big());for(U32 i=0;i<n;i++)V.push_back(r.big());
  ids.fill(-1);U32 ne=r.u32();std::vector<Z>rows=e,occ(n);occ[0]=D*Vden;
  for(U32 k=0;k<ne;k++){
   U8 y=r.u8();U32 i=r.u32(),j=r.u32();Z w=r.big();require(y!=marker&&i<n&&j<n&&w>0,"edge");
   if(ids[y]<0){ids[y]=int(by.size());by.emplace_back();}
   rows[i]+=w;occ[j]+=V[i]*w;by[ids[y]].push_back({i,j,std::move(w)});edges++;
  }
  r.end();Z end=0;for(U32 i=0;i<n;i++){require(e[i]>0&&V[i]>0&&rows[i]==D&&occ[i]==D*V[i],"exact graph occupancy/rows");end+=V[i]*e[i];}
  require(end==D*Vden,"absorption");
  bytes=sizeof(*this)+alloc(e)+alloc(V)+alloc(by)+limb(D)+limb(Vden);
  for(auto&x:e)bytes+=limb(x);for(auto&x:V)bytes+=limb(x);
  for(auto&x:by){bytes+=alloc(x);for(auto&e:x)bytes+=limb(e.w);}
 }
 std::vector<Q> init(const Q&c)const{std::vector<Q>v(n);if(rev){for(U32 i=0;i<n;i++)v[i]=c*qr(e[i],D);}else v[0]=c;return v;}
 Q mass(const std::vector<Q>&r)const{
  Q s=0;if(rev){for(U32 i=0;i<n;i++)s+=r[i]*V[i];s/=Vden;}else for(auto&x:r)s+=x;return s;
 }
 Q terminal(const std::vector<Q>&r)const{
  if(rev)return r[0];Q s=0;for(U32 i=0;i<n;i++)s+=r[i]*e[i];s/=D;return s;
 }
 std::vector<Q> step(const std::vector<Q>&r,U8 y)const{
  std::vector<Q>z(n);int k=ids[y];if(k<0)return z;
  if(rev){for(auto&e:by[k])z[e.i]+=r[e.j]*e.w;}else{for(auto&e:by[k])z[e.j]+=r[e.i]*e.w;}
  for(auto&x:z)x/=D;return z;
 }
};
struct NT{
 U64 D;std::vector<U32>offs,dst,coff,cid;std::vector<U8>sym;std::vector<U64>total,term,live,ct;size_t bytes=0;
 struct Temp{std::vector<std::pair<U8,U32>>ch;std::vector<std::pair<U32,U64>>C;U64 t=0,z=0;};
 static void add(U64&x,U64 y,U64 D){require(y<=D&&x<=D-y,"ticket sum");x+=y;}
 NT(Read&r){
  D=r.u64();require(D>0,"trie denominator");U32 n=r.u32();std::vector<Temp>a(1);
  for(U32 i=0;i<n;i++){
   U32 l=r.u32();require(l>0&&l<=r.n-r.i,"literal length");U32 u=0;
   for(U32 j=0;j<l;j++){
    U8 y=r.u8();auto it=std::find_if(a[u].ch.begin(),a[u].ch.end(),[&](auto&x){return x.first==y;});
    if(it==a[u].ch.end()){require(a.size()<std::numeric_limits<U32>::max(),"trie states");U32 v=U32(a.size());a[u].ch.push_back({y,v});a.emplace_back();u=v;}else u=it->second;
   }
   U64 w=r.u64();U32 d=r.u32();require(w>0&&w<=D,"atom ticket");
   if(d==0xffffffffU)add(a[u].t,w,D);else a[u].C.push_back({d,w});
  }
  r.end();for(size_t i=a.size();i--;){U64 z=a[i].t;for(auto [d,w]:a[i].C)add(z,w,D);for(auto [y,j]:a[i].ch)add(z,a[j].z,D);a[i].z=z;}
  require(a[0].z==D&&a[0].t==0&&a[0].C.empty(),"trie root law");
  offs.reserve(a.size()+1);coff.reserve(a.size()+1);total.reserve(a.size());term.reserve(a.size());live.reserve(a.size());offs.push_back(0);coff.push_back(0);
  for(auto&x:a){
   std::sort(x.ch.begin(),x.ch.end());U64 L=0;
   for(auto [y,j]:x.ch){sym.push_back(y);dst.push_back(j);add(L,a[j].z,D);}
   for(auto [d,w]:x.C){cid.push_back(d);ct.push_back(w);}
   require(sym.size()<=0xffffffffU&&cid.size()<=0xffffffffU,"trie index");offs.push_back(U32(sym.size()));coff.push_back(U32(cid.size()));total.push_back(x.z);term.push_back(x.t);live.push_back(L);
  }
  bytes=sizeof(*this)+alloc(offs)+alloc(dst)+alloc(coff)+alloc(cid)+alloc(sym)+alloc(total)+alloc(term)+alloc(live)+alloc(ct);
 }
 U32 child(U32 u,U8 y)const{for(U32 i=offs[u];i<offs[u+1];i++){if(sym[i]==y)return dst[i];if(sym[i]>y)break;}return 0xffffffffU;}
};
struct NB{
 std::shared_ptr<NT>t;std::shared_ptr<NG>g;U32 node=0;Q c=0;std::vector<Q>r;
 static NB trie(std::shared_ptr<NT>t,Q c,U32 u=0){NB b;b.t=std::move(t);b.c=std::move(c);b.node=u;return b;}
 static NB graph(std::shared_ptr<NG>g,std::vector<Q>r){NB b;b.g=std::move(g);b.r=std::move(r);return b;}
 Q mass()const{if(t)return c*qr(zu(t->live[node]),zu(t->D));return g->mass(r);}
 Q peek(U8 y)const{
  if(t){U32 j=t->child(node,y);return j==0xffffffffU?Q(0):c*qr(zu(t->total[j]),zu(t->D));}
  if(y==g->marker)return g->terminal(r);
  return g->mass(g->step(r,y));
 }
};
using Ensure=int(*)(U32);
struct NativeKernel{
 std::unique_ptr<Interface>base;U32 state;bool first=true;std::array<U8,256>support{};
 Z B=1;Q Zcur=1,ordinary=1;bool prepared=false;std::vector<NB>open,fresh;std::map<U32,std::shared_ptr<NG>>graphs;
 size_t cap,staticbytes=0,peakdeclared=0,peaktrie=0,tries=0,nodes=0,peeks=0,merges=0,coords=0,maxcoef=0,maxden=0,steps=0,peakactive=0;
 double graphsec=0,triesec=0,stepsec=0;std::string result;
 NativeKernel(const U8*cp,size_t n,size_t C,const U8*s):cap(C){
  Interface*p=pm_create(cp,n,1,0);require(p,"base compile");base.reset(p);state=ps_root(p);std::copy(s,s+256,support.begin());
 }
 size_t triebytes()const{
  std::set<const NT*>seen;size_t z=0;for(auto*V:{&open,&fresh})for(auto&b:*V)if(b.t&&seen.insert(b.t.get()).second)z+=b.t->bytes;return z;
 }
 void checkcap(){size_t z=triebytes();require(staticbytes+z<=cap,"native graph/trie cap");peaktrie=std::max(peaktrie,z);peakdeclared=std::max(peakdeclared,staticbytes+z);}
 void setcap(size_t x){cap=x;checkcap();}
 void graph(U32 id,Read&r){
  require(!graphs.count(id),"duplicate graph");auto t=Clock::now();auto g=std::make_shared<NG>(r);
  require(g->bytes<=cap-staticbytes-triebytes(),"native static graph cap");staticbytes+=g->bytes;graphs.emplace(id,g);graphsec+=seconds(t);checkcap();
 }
 std::shared_ptr<NG> need(U32 id,Ensure fn){
  auto it=graphs.find(id);if(it==graphs.end()){require(fn&&fn(id)>0,"graph callback fallback");it=graphs.find(id);require(it!=graphs.end(),"graph not registered");}return it->second;
 }
 void begin(Q r){require(!prepared&&fresh.empty()&&r>=0&&r<=1,"begin");ordinary=Q(B)*r;prepared=true;}
 void offer_trie(Q w,Read&r){
  require(prepared&&w>0,"offer trie");auto t=Clock::now();auto T=std::make_shared<NT>(r);
  require(T->bytes<=cap-staticbytes-triebytes(),"native trie cap");fresh.push_back(NB::trie(T,Q(B)*w));tries++;nodes+=T->total.size();triesec+=seconds(t);checkcap();
 }
 void offer_graph(Q w,U32 id,Ensure f){
  require(prepared&&w>0,"offer graph");auto g=need(id,f);Q c=Q(B)*w;auto R=g->init(c);require(g->mass(R)==c,"graph init");fresh.push_back(NB::graph(g,std::move(R)));
 }
 static Q sum_mass(const std::vector<NB>&A){Q q=0;for(auto&b:A)q+=b.mass();return q;}
 void merge_add(std::vector<NB>&A,NB b){
  for(auto&a:A){
   if(b.t&&a.t==b.t&&a.node==b.node){a.c+=b.c;merges++;return;}
   if(b.g&&a.g==b.g){require(a.r.size()==b.r.size(),"merge size");for(size_t i=0;i<a.r.size();i++)a.r[i]+=b.r[i];merges++;return;}
  }
  A.push_back(std::move(b));
 }
 void advance(NB&b,U8 y,const Q&v,Q&nextB,std::vector<NB>&out,Ensure cb){
  if(v==0)return;Q B0=0;std::vector<NB>T;
  if(b.t){
   auto&t=*b.t;U32 j=t.child(b.node,y);require(j!=0xffffffffU,"trie transition");B0=b.c*qr(zu(t.term[j]),zu(t.D));
   for(U32 i=t.coff[j];i<t.coff[j+1];i++){Q c=b.c*qr(zu(t.ct[i]),zu(t.D));auto g=need(t.cid[i],cb);auto r=g->init(c);require(g->mass(r)==c,"continuation init");T.push_back(NB::graph(g,std::move(r)));}
   if(t.live[j])T.push_back(NB::trie(b.t,b.c,j));
  }else if(y==b.g->marker)B0=b.g->terminal(b.r);
  else T.push_back(NB::graph(b.g,b.g->step(b.r,y)));
  require(B0+sum_mass(T)==v,"block conservation");nextB+=B0;for(auto&x:T)merge_add(out,std::move(x));
 }
 void rebase(Q b,std::vector<NB>&A,Q U){
  if(A.empty()){B=1;Zcur=1;return;}
  std::vector<Q*>C{&b};for(auto&x:A)if(x.t)C.push_back(&x.c);else for(auto&v:x.r)C.push_back(&v);
  Z D=1;for(Q*x:C){Z d=x->get_den();mpz_lcm(D.get_mpz_t(),D.get_mpz_t(),d.get_mpz_t());}
  std::vector<Z>I;Z g=0;for(Q*x:C){Z n=x->get_num()*(D/x->get_den());I.push_back(n);mpz_gcd(g.get_mpz_t(),g.get_mpz_t(),n.get_mpz_t());}
  require(g>0,"gcd");for(size_t i=0;i<C.size();i++){I[i]/=g;*C[i]=Q(I[i]);maxcoef=std::max(maxcoef,bits(I[i]));}
  B=I[0];Zcur=U*qr(D,g);require(Zcur==Q(B)+sum_mass(A),"global rebase");coords=std::max(coords,C.size());
 }
 const char* run(U8 y,bool greedy,Ensure cb,U8*chosen,bool probability=true){
  auto t=Clock::now();if(!prepared)ordinary=Q(B);
  require(ordinary+sum_mass(open)+sum_mass(fresh)==Zcur,"start mass");
  std::vector<NB>A=open;A.insert(A.end(),fresh.begin(),fresh.end());peakactive=std::max(peakactive,A.size());
  std::array<U64,256>n{};if(greedy){require(ps_vector(base.get(),state,first,n.data())==0,"base vector");U32 j=0;for(U32 i=1;i<256;i++)if(n[i]>n[j])j=i;y=U8(j);}
  else require(ps_num(base.get(),state,first,y,&n[y])==0,"base num");
  Z scale=Z(1)<<64;auto calc=[&](U8 x,std::vector<Q>&V){
   V.clear();Q z=ordinary*qr(zu(n[x]),scale);
   for(auto&b:A){Q v=support[x]?b.peek(x):Q(0);if(support[x])peeks++;V.push_back(v);z+=v;}return z;
  };
  std::vector<Q>val,best;Q U=calc(y,best);
  if(greedy&&!A.empty())for(U32 i=0;i<256;i++)if(support[i]&&i!=y){
   Q z=calc(U8(i),val);if(z>U||(z==U&&i<y)){U=z;y=U8(i);best=val;}
  }
  require(U>0&&U<=Zcur,"selected mass");Q cond; if(probability){cond=U/Zcur;maxden=std::max(maxden,bits(cond.get_den()));}
  Q nextB=ordinary*qr(zu(n[y]),scale);std::vector<NB>next;
  for(size_t i=0;i<A.size();i++)advance(A[i],y,best[i],nextB,next,cb);
  require(nextB+sum_mass(next)==U,"global selected conservation");rebase(nextB,next,U);
  open=std::move(next);fresh.clear();prepared=false;U32 s;require(ps_next(base.get(),state,y,&s)==0,"base advance");state=s;first=false;checkcap();
  if(probability){result=cond.get_num().get_str()+"/"+cond.get_den().get_str();}else result="ok";*chosen=y;steps++;stepsec+=seconds(t);return result.c_str();
 }
 std::string stats()const{
  std::ostringstream o;o<<"{\"cap\":"<<cap<<",\"static_graph_bytes\":"<<staticbytes<<",\"live_trie_bytes\":"<<triebytes()<<",\"peak_declared\":"<<peakdeclared<<",\"peak_trie\":"<<peaktrie<<",\"graphs\":"<<graphs.size()<<",\"tries\":"<<tries<<",\"trie_nodes\":"<<nodes<<",\"peeks\":"<<peeks<<",\"merges\":"<<merges<<",\"max_coordinates\":"<<coords<<",\"max_coefficient_bits\":"<<maxcoef<<",\"max_cond_denom_bits\":"<<maxden<<",\"steps\":"<<steps<<",\"max_active\":"<<peakactive<<",\"graph_parse_sec\":"<<graphsec<<",\"trie_build_sec\":"<<triesec<<",\"step_sec\":"<<stepsec<<"}";return o.str();
 }
};
thread_local std::string nb_error;
extern "C"{
 const char* nb_err(){return nb_error.c_str();}
 NativeKernel* nb_create(const U8*p,size_t n,size_t cap,const U8*s){try{return new NativeKernel(p,n,cap,s);}catch(const std::exception&e){nb_error=e.what();return nullptr;}}
 void nb_delete(NativeKernel*k){delete k;}
 int nb_cap(NativeKernel*k,size_t c){try{k->setcap(c);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 int nb_graph(NativeKernel*k,U32 id,const U8*p,size_t n){try{Read r{p,n};k->graph(id,r);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 int nb_begin(NativeKernel*k,const U8*p,size_t n){try{Read r{p,n};Q q=r.rat();r.end();k->begin(q);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 int nb_trie(NativeKernel*k,const U8*p,size_t n){try{Read r{p,n};Q q=r.rat();k->offer_trie(q,r);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 int nb_offer(NativeKernel*k,U32 id,const U8*p,size_t n,Ensure cb){try{Read r{p,n};Q q=r.rat();r.end();k->offer_graph(q,id,cb);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 const char* nb_step(NativeKernel*k,U8 y,int greedy,Ensure f,U8*out){try{return k->run(y,greedy,f,out);}catch(const std::exception&e){nb_error=e.what();return nullptr;}}
 int nb_fast(NativeKernel*k,U8 y,int greedy,Ensure f,U8*out){try{k->run(y,greedy,f,out,false);return 0;}catch(const std::exception&e){nb_error=e.what();return -1;}}
 size_t nb_stats(NativeKernel*k,char*p,size_t n){auto s=k->stats();if(p&&n>s.size())std::memcpy(p,s.c_str(),s.size()+1);return s.size()+1;}
}
