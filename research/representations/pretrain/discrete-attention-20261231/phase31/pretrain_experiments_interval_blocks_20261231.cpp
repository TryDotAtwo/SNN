// Certified positive fixed-word interval greedy. GMP only static coefficient
// compilation; dynamic interval state uses uint64 + uint128, exact fallback.
#include "native_blocks_fast.cpp"
using W128=unsigned __int128;
struct Iv{U64 l=0,h=0;};
struct Ops{
 U32 b;U64 D;
 Ops(U32 b):b(b),D(U64(1)<<b){require(b>=1&&b<=63,"interval bits");}
 Iv zero()const{return {};}Iv one()const{return {D,D};}
 Iv add(Iv a,Iv c)const{W128 l=W128(a.l)+c.l,h=W128(a.h)+c.h;require(l<=D,"interval lower exceeds probability cap");return {U64(l),U64(std::min<W128>(D,h))};}
 Iv mul(Iv a,Iv c)const{W128 l=W128(a.l)*c.l,h=W128(a.h)*c.h;return {U64(l>>b),U64((h>>b)+bool(h&(D-1)))};}
 Iv frac(U64 n,U64 d)const{require(d&&n<=d,"ticket ratio");W128 x=W128(n)<<b;U64 l=U64(x/d);return {l,l+bool(x%d)};}
 Iv frac(const Z&n,const Z&d)const{
  require(n>=0&&d>0&&n<=d,"positive coefficient");Z x=n<<b,q,r;mpz_fdiv_qr(q.get_mpz_t(),r.get_mpz_t(),x.get_mpz_t(),d.get_mpz_t());U64 l=q.get_ui();return {l,l+U64(r!=0)};
 }
 Iv frac(const Q&q)const{return frac(q.get_num(),q.get_den());}
 Iv base(U64 n)const{U32 s=64-b;U64 l=n>>s,mask=(U64(1)<<s)-1;return {l,l+bool(n&mask)};}
 Iv sum(const std::vector<Iv>&r)const{Iv z{};for(auto x:r)z=add(z,x);return z;}
};
struct IE{U32 i,j;Iv p;};
struct IG{
 U32 n;U8 marker;std::array<int,256>ids;std::vector<std::vector<IE>>by;std::vector<Iv>init,terminal;size_t bytes;
 IG(Read&r,const Ops&o){
  NG g(r);n=g.n;marker=g.marker;ids.fill(-1);init.resize(n);terminal.resize(n);
  for(U32 i=0;i<n;i++){
   if(g.rev){init[i]=o.frac(g.V[i]*g.e[i],g.Vden*g.D);terminal[i]=i==0?o.frac(g.Vden,g.V[0]):Iv{};}
   else{init[i]=i==0?o.one():Iv{};terminal[i]=o.frac(g.e[i],g.D);}
  }
  for(U32 y=0;y<256;y++)if(g.ids[y]>=0){
   ids[y]=int(by.size());by.emplace_back();auto&v=by.back();
   for(auto&e:g.by[g.ids[y]]){
    if(g.rev)v.push_back({e.j,e.i,o.frac(g.V[e.i]*e.w,g.D*g.V[e.j])});
    else v.push_back({e.i,e.j,o.frac(e.w,g.D)});
   }
  }
  bytes=sizeof(*this)+alloc(by)+alloc(init)+alloc(terminal);for(auto&v:by)bytes+=alloc(v);
 }
 std::vector<Iv> start(Iv w,const Ops&o)const{std::vector<Iv>r(n);for(U32 i=0;i<n;i++)r[i]=o.mul(w,init[i]);return r;}
 Iv term(const std::vector<Iv>&r,const Ops&o)const{Iv z{};for(U32 i=0;i<n;i++)z=o.add(z,o.mul(r[i],terminal[i]));return z;}
 std::vector<Iv> step(const std::vector<Iv>&r,U8 y,const Ops&o)const{
  std::vector<Iv>z(n);int k=ids[y];if(k<0)return z;for(auto&e:by[k])z[e.j]=o.add(z[e.j],o.mul(r[e.i],e.p));return z;
 }
};
struct IB{
 std::shared_ptr<NT>t;std::shared_ptr<IG>g;U32 node=0;Iv c{};std::vector<Iv>r;
 static IB trie(std::shared_ptr<NT>t,Iv c,U32 u=0){IB b;b.t=std::move(t);b.c=c;b.node=u;return b;}
 static IB graph(std::shared_ptr<IG>g,std::vector<Iv>r){IB b;b.g=std::move(g);b.r=std::move(r);return b;}
 Iv mass(const Ops&o)const{return t?c:o.sum(r);}
 Iv peek(U8 y,const Ops&o)const{
  if(t){U32 j=t->child(node,y);if(j==0xffffffffU)return {};return o.mul(c,o.frac(t->total[j],t->live[node]));}
  if(y==g->marker)return g->term(r,o);
  return o.sum(g->step(r,y,o));
 }
};
struct IntervalKernel{
 Ops op;std::unique_ptr<Interface>base;U32 state;bool first=true;std::array<U8,256>support{};
 Iv B,ordinary,lastZ,lastU;bool prepared=false;std::vector<IB>open,fresh;
 std::map<U32,std::shared_ptr<IG>>graphs;size_t cap,staticbytes=0,peakdeclared=0,peaktrie=0,tries=0,nodes=0,peeks=0,merges=0,coords=0,steps=0,peakactive=0,resets=0,certified=0,baseonly=0,ambiguous=0,maxwidth=0;
 size_t maxrun=0,runlength=0,lshift=0,rshift=0;U64 minmargin=std::numeric_limits<U64>::max();double graphsec=0,triesec=0,stepsec=0;
 IntervalKernel(const U8*cp,size_t n,size_t C,const U8*s,U32 b):op(b),B(op.one()),ordinary(op.one()),cap(C){
  Interface*p=pm_create(cp,n,1,0);require(p,"base compile");base.reset(p);state=ps_root(p);std::copy(s,s+256,support.begin());
 }
 size_t triebytes()const{
  std::set<const NT*>seen;size_t z=0;for(auto*V:{&open,&fresh})for(auto&b:*V)if(b.t&&seen.insert(b.t.get()).second)z+=b.t->bytes;return z;
 }
 void checkcap(){size_t z=triebytes();require(staticbytes+z<=cap,"native graph/trie cap");peaktrie=std::max(peaktrie,z);peakdeclared=std::max(peakdeclared,staticbytes+z);}
 void setcap(size_t x){cap=x;checkcap();}
 void graph(U32 id,Read&r){
  require(!graphs.count(id),"duplicate graph");auto t=Clock::now();auto g=std::make_shared<IG>(r,op);
  require(g->bytes<=cap-staticbytes-triebytes(),"interval graph cap");staticbytes+=g->bytes;graphs.emplace(id,g);graphsec+=seconds(t);checkcap();
 }
 std::shared_ptr<IG> need(U32 id,Ensure fn){
  auto it=graphs.find(id);if(it==graphs.end()){require(fn&&fn(id)>0,"graph callback fallback");it=graphs.find(id);require(it!=graphs.end(),"graph not registered");}return it->second;
 }
 Iv sum_mass(const std::vector<IB>&A)const{Iv z{};for(auto&b:A)z=op.add(z,b.mass(op));return z;}
 void begin(Q r){require(!prepared&&fresh.empty()&&r>=0&&r<=1,"begin");ordinary=op.mul(B,op.frac(r));prepared=true;}
 void offer_trie(Q w,Read&r){
  require(prepared&&w>0,"offer trie");auto t=Clock::now();auto T=std::make_shared<NT>(r);
  require(T->bytes<=cap-staticbytes-triebytes(),"interval trie cap");Iv m=op.mul(B,op.frac(w));if(m.h)fresh.push_back(IB::trie(T,m));tries++;nodes+=T->total.size();triesec+=seconds(t);checkcap();
 }
 void offer_graph(Q w,U32 id,Ensure f){
  require(prepared&&w>0,"offer graph");auto g=need(id,f);Iv m=op.mul(B,op.frac(w));auto R=g->start(m,op);if(op.sum(R).h)fresh.push_back(IB::graph(g,std::move(R)));
 }
 void merge_add(std::vector<IB>&A,IB b){
  if(!b.mass(op).h)return;
  for(auto&a:A){
   if(b.t&&a.t==b.t&&a.node==b.node){a.c=op.add(a.c,b.c);merges++;return;}
   if(b.g&&a.g==b.g){for(size_t i=0;i<a.r.size();i++)a.r[i]=op.add(a.r[i],b.r[i]);merges++;return;}
  }
  A.push_back(std::move(b));
 }
 void advance(IB&b,U8 y,Iv v,Iv&nextB,std::vector<IB>&out,Ensure cb){
  if(!v.h)return;Iv done{};std::vector<IB>T;
  if(b.t){
   auto&t=*b.t;U32 j=t.child(b.node,y);require(j!=0xffffffffU,"trie transition");U64 dl=t.live[b.node];require(dl>0,"live node");
   done=op.mul(b.c,op.frac(t.term[j],dl));
   for(U32 i=t.coff[j];i<t.coff[j+1];i++){
    Iv w=op.mul(b.c,op.frac(t.ct[i],dl));if(!w.h)continue;
    auto g=need(t.cid[i],cb);T.push_back(IB::graph(g,g->start(w,op)));
   }
   if(t.live[j])T.push_back(IB::trie(b.t,op.mul(b.c,op.frac(t.live[j],dl)),j));
  }else if(y==b.g->marker)done=b.g->term(b.r,op);
  else T.push_back(IB::graph(b.g,b.g->step(b.r,y,op)));
  Iv c=op.add(done,sum_mass(T));require(c.l<=v.h&&v.l<=c.h,"block interval conservation enclosure");nextB=op.add(nextB,done);for(auto&x:T)merge_add(out,std::move(x));
 }
 void rescale(Iv b,std::vector<IB>&A){
  if(A.empty()){require(b.h>0,"zero boundary");B=op.one();resets++;runlength=0;return;}
  std::vector<Iv*>C{&b};for(auto&x:A)if(x.t)C.push_back(&x.c);else for(auto&v:x.r)C.push_back(&v);
  auto upper=[&](){W128 z=0;for(auto*x:C)z+=x->h;return z;};
  W128 u=upper();require(u>0,"lost interval mass");
  while(u>op.D){for(auto*x:C){x->l>>=1;x->h=(x->h>>1)+(x->h&1);}W128 v=upper();require(v<u,"insufficient interval word capacity");u=v;rshift++;}
  while(u*2<=op.D){for(auto*x:C){x->l<<=1;x->h<<=1;}u*=2;lshift++;}
  W128 l=0;for(auto*x:C){require(x->l<=x->h&&x->h<=op.D,"interval bounds");l+=x->l;}
  require(l<=u&&u<=op.D,"rescale enclosure");maxwidth=std::max(maxwidth,size_t(u-l));coords=std::max(coords,C.size());B=b;runlength++;maxrun=std::max(maxrun,runlength);
 }
 int run(U8 y,bool greedy,Ensure cb,U8*chosen){
  auto t=Clock::now();lastZ=op.add(B,sum_mass(open));require(lastZ.h>0,"current positive mass");
  if(!prepared)ordinary=B;
  std::vector<IB>A=open;A.insert(A.end(),fresh.begin(),fresh.end());peakactive=std::max(peakactive,A.size());
  std::array<U64,256>n{};if(greedy){require(ps_vector(base.get(),state,first,n.data())==0,"base vector");U32 j=0;for(U32 i=1;i<256;i++)if(n[i]>n[j])j=i;y=U8(j);}
  else require(ps_num(base.get(),state,first,y,&n[y])==0,"base num");
  auto calc=[&](U8 x,std::vector<Iv>&V){
   V.clear();Iv z=op.mul(ordinary,op.base(n[x]));for(auto&b:A){Iv v=support[x]?b.peek(x,op):Iv{};if(support[x])peeks++;V.push_back(v);z=op.add(z,v);}return z;
  };
  std::vector<Iv>val,best;Iv U=calc(y,best);
  if(greedy){
   if(A.empty()){baseonly++;certified++;}
   else{
    std::array<Iv,256>V{};std::array<bool,256>mask{};mask[y]=true;V[y]=U;mask[0]=true;
    for(U32 i=0;i<256;i++)if((support[i]||i==0)&&i!=y){
     Iv z=calc(U8(i),val);V[i]=z;mask[i]=true;
     if(z.l>U.l||(z.l==U.l&&i<y)){U=z;y=U8(i);best=val;}
    }
    U64 margin=std::numeric_limits<U64>::max();
    for(U32 i=0;i<256;i++)if(mask[i]&&i!=y){
     if(V[i].h>U.l||(V[i].h==U.l&&i<y)){ambiguous++;throw std::runtime_error("uncertified interval greedy");}
     margin=std::min(margin,U.l-V[i].h);
    }
    minmargin=std::min(minmargin,margin);certified++;
   }
  }
  require(U.h>0,"selected positive enclosure");lastU=U;Iv nextB=op.mul(ordinary,op.base(n[y]));std::vector<IB>next;
  for(size_t i=0;i<A.size();i++)advance(A[i],y,best[i],nextB,next,cb);
  Iv z=op.add(nextB,sum_mass(next));require(z.l<=U.h&&U.l<=z.h,"global interval conservation enclosure");
  rescale(nextB,next);open=std::move(next);fresh.clear();prepared=false;U32 s;require(ps_next(base.get(),state,y,&s)==0,"base advance");state=s;first=false;checkcap();
  *chosen=y;steps++;stepsec+=seconds(t);return 0;
 }
 std::string stats()const{
  std::ostringstream o;o<<"{\"word_bits\":"<<op.b<<",\"cap\":"<<cap<<",\"static_graph_bytes\":"<<staticbytes<<",\"live_trie_bytes\":"<<triebytes()<<",\"peak_declared\":"<<peakdeclared<<",\"peak_trie\":"<<peaktrie<<",\"graphs\":"<<graphs.size()<<",\"tries\":"<<tries<<",\"trie_nodes\":"<<nodes<<",\"peeks\":"<<peeks<<",\"merges\":"<<merges<<",\"max_coordinates\":"<<coords<<",\"steps\":"<<steps<<",\"max_active\":"<<peakactive<<",\"empty_resets\":"<<resets<<",\"max_active_run\":"<<maxrun<<",\"certified_greedy\":"<<certified<<",\"base_only_greedy\":"<<baseonly<<",\"ambiguous\":"<<ambiguous<<",\"max_total_width_ticks\":"<<maxwidth<<",\"min_nontrivial_margin_ticks\":"<<(minmargin==std::numeric_limits<U64>::max()?0:minmargin)<<",\"left_shift_steps\":"<<lshift<<",\"right_shift_steps\":"<<rshift<<",\"graph_parse_sec\":"<<graphsec<<",\"trie_build_sec\":"<<triesec<<",\"step_sec\":"<<stepsec<<"}";return o.str();
 }
};
thread_local std::string ib_error;
extern "C"{
 const char* ib_err(){return ib_error.c_str();}
 IntervalKernel* ib_create(const U8*p,size_t n,size_t cap,const U8*s,U32 b){try{require(b>=1&&b<=63,"interval bits");return new IntervalKernel(p,n,cap,s,b);}catch(const std::exception&e){ib_error=e.what();return nullptr;}}
 void ib_delete(IntervalKernel*k){delete k;}
 int ib_cap(IntervalKernel*k,size_t c){try{k->setcap(c);return 0;}catch(const std::exception&e){ib_error=e.what();return -1;}}
 int ib_graph(IntervalKernel*k,U32 id,const U8*p,size_t n){try{Read r{p,n};k->graph(id,r);return 0;}catch(const std::exception&e){ib_error=e.what();return -1;}}
 int ib_begin(IntervalKernel*k,const U8*p,size_t n){try{Read r{p,n};Q q=r.rat();r.end();k->begin(q);return 0;}catch(const std::exception&e){ib_error=e.what();return -1;}}
 int ib_trie(IntervalKernel*k,const U8*p,size_t n){try{Read r{p,n};Q q=r.rat();k->offer_trie(q,r);return 0;}catch(const std::exception&e){ib_error=e.what();return -1;}}
 int ib_offer(IntervalKernel*k,U32 id,const U8*p,size_t n,Ensure cb){try{Read r{p,n};Q q=r.rat();r.end();k->offer_graph(q,id,cb);return 0;}catch(const std::exception&e){ib_error=e.what();return -1;}}
 int ib_fast(IntervalKernel*k,U8 y,int greedy,Ensure cb,U8*out){try{return k->run(y,greedy,cb,out);}catch(const std::exception&e){ib_error=e.what();return -1;}}
 void ib_bounds(IntervalKernel*k,U64*out){out[0]=k->lastU.l;out[1]=k->lastU.h;out[2]=k->lastZ.l;out[3]=k->lastZ.h;}
 size_t ib_stats(IntervalKernel*k,char*p,size_t n){auto s=k->stats();if(p&&n>s.size())std::memcpy(p,s.c_str(),s.size()+1);return s.size()+1;}
}
