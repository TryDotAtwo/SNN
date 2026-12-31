// Frozen hierarchical categorical interpolation: exact immutable law
// DAG, causal selected-context Aho-Corasick, grouped native NLL/export.
#include "semantic_context_online.cpp"
#include <numeric>
namespace frozen_context {
using QI=__int128_t;
struct InRow{U co,cl,wo,wn,lambda;};
struct InWeight{U byte,ticket;};
struct Weight{U ticket;uint8_t byte;};
struct Node{UI first=0,degree=0,fail=0,emit=0,direct=0,depth=0;};
struct TmpEdge{UI dst,next;uint8_t byte;};
struct Edge{UI dst;uint8_t byte;};
struct Row{U off=0,n=0,lambda=1;W den=1,D=0;UI node=0,parent=0;U bits=8;int map=-1;};
struct Memo{U key=UINT64_MAX;R value{};};
struct LogSlot{U m=0,lo=0,hi=0;};
struct Word{U lo,hi;};
struct Score{Word raw_lo,raw_hi,paid_lo,paid_hi;U ticks=0,events=0,docs=0,pairs=0,route=0,chunks=0,goto_dense=0,lookups=0,failures=0,
 exact_word=0,wide_interval=0,memo_hits=0,log_calls=0,log_hits=0,named_scratch=0;double prepare=0,scan=0,score=0,total=0;};
struct Plan{U rows=0,nodes=0,edges=0,weights=0,maxdepth=0,maxchain=0,word_rows=0,wide_rows=0,named=0,peak_named=0,memo=0,log_cache=0,dense_bytes=0;
 double seconds=0;};
struct SessionStats{U bytes=0,lookups=0,failures=0,exact_word=0,wide_interval=0,memo_hits=0,map_exact_words=0,map_big=0;};
static_assert(sizeof(InRow)==40&&sizeof(InWeight)==16&&sizeof(Weight)==16&&sizeof(Node)==24&&sizeof(TmpEdge)==12&&sizeof(Edge)==8&&sizeof(Word)==16);
static void inc(U&x,U y=1){x=checked(W(x)+y);}
static U wb(W x){U h=U(x>>64);return h?128-__builtin_clzll(h):x?64-__builtin_clzll(U(x)):0;}
static U hash(U x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static Word word(W x){return {U(x),U(x>>64)};}
static W add(W a,W b){if(b>~W(0)-a)throw std::overflow_error("frozen ticks");return a+b;}
static W mul(W a,W b){if(a&&b>~W(0)/a)throw std::overflow_error("frozen ticks");return a*b;}
static void timecheck(Clock::time_point t,double budget){if(!(budget>0)||elapsed(t)>budget)throw std::length_error("frozen deadline");}
static R proper(R x){
 x=kr(x);S z=norm(W(1),0,false);if(cmpS(x.lo,z)>0)throw std::runtime_error("frozen probability lower");
 if(cmpS(x.hi,z)>0)x.hi=z;return x;
}
struct Log{
 unsigned p;std::vector<LogSlot>&T;Score&st;
 Log(unsigned p,std::vector<LogSlot>&t,Score&s):p(p),T(t),st(s){if(!p||p>55)throw std::invalid_argument("frozen log precision");}
 U fraction(U m,bool up){
  U bit0=U(1)<<63;if(m<bit0)throw std::logic_error("log mantissa");if(m==bit0)return 0;U q=0;
  for(unsigned k=0;k<p;k++){
   W z=W(m)*m;unsigned b=(z>>127)!=0,sh=63+b;W y=z>>sh;if(up&&(z&((W(1)<<sh)-1)))++y;
   if(y==(W(1)<<64)){if(b)throw std::logic_error("log carry");b=1;y=bit0;}
   if(y<bit0||y>UINT64_MAX)throw std::logic_error("log square");q=q<<1|b;m=U(y);
  }return q+U(up&&m!=bit0);
 }
 std::pair<U,U> parts(U m){
  inc(st.log_calls);auto*s=T.empty()?nullptr:&T[hash(m)%T.size()];if(s&&s->m==m){inc(st.log_hits);return {s->lo,s->hi};}
  U a=fraction(m,false),b=fraction(m,true);if(s)*s={m,a,b};return {a,b};
 }
 std::pair<QI,QI> interval(R x){
  if(!x.lo.m||!x.hi.m)throw std::domain_error("frozen positive law");auto a=parts(x.lo.m),b=x.hi.m==x.lo.m?a:parts(x.hi.m);QI tick=QI(1)<<p;
  return {(QI(x.lo.e)+63)*tick+a.first,(QI(x.hi.e)+63)*tick+b.second};
 }
 std::pair<W,W> nll(R p){
  auto q=interval(proper(p));if(q.first>0)throw std::logic_error("positive log-prob");return {q.second>0?0:W(-q.second),W(-q.first)};
 }
 std::pair<W,W> ratio(W n,W d){
  if(!n||n>d)throw std::logic_error("frozen exact ratio");auto a=interval(ki(d)),b=interval(ki(n));
  QI lo=a.first-b.second,hi=a.second-b.first;if(hi<0)throw std::logic_error("negative exact NLL");return {lo<0?0:W(lo),W(hi)};
 }
};
class Model{
 public:
 U mem;std::vector<Node>N;std::vector<Edge>E;std::vector<Row>F;std::vector<Weight>A;
 std::vector<UI>breadth,dense;std::vector<Memo>memo;std::vector<LogSlot>logcache;unsigned logp=0;
 std::vector<UI>chain;Plan st;
 U named()const{return checked(W(N.capacity())*sizeof(Node)+W(E.capacity())*sizeof(Edge)+W(F.capacity())*sizeof(Row)+W(A.capacity())*sizeof(Weight)
  +W(breadth.capacity()+dense.capacity()+chain.capacity())*sizeof(UI)+W(memo.capacity())*sizeof(Memo)+W(logcache.capacity())*sizeof(LogSlot));}
 void peak(W z){if(z>mem)throw std::length_error("frozen named cap");st.peak_named=std::max(st.peak_named,checked(z));}
 Model(const uint8_t*ctx,U nc,const InRow*rows,U nr,const InWeight*ww,U nw,U m,U memo_n,U log_n,double budget):mem(m){
  auto start=Clock::now();if(!mem||nc>=UINT32_MAX||nr>=UINT32_MAX||nr&&!rows||nc&&!ctx||nw&&!ww)throw std::invalid_argument("frozen input ABI");
  W maximum=W(nc)+1,base=maximum*(sizeof(Node)+sizeof(Edge)+sizeof(TmpEdge)+sizeof(UI))+W(nr+1)*sizeof(Row)+W(nw)*sizeof(Weight)
    +W(memo_n)*sizeof(Memo)+W(log_n)*sizeof(LogSlot)+W(nr+1)*(sizeof(UI)+sizeof(U))+sizeof(std::array<Edge,256>);
  if(base>mem||base>SIZE_MAX)throw std::length_error("frozen preparation upper");
  N.reserve(size_t(maximum));N.emplace_back();F.resize(nr+1);F[0].D=256;F[0].map=0;A.reserve(nw);
  std::vector<TmpEdge>tmp;tmp.reserve(size_t(maximum));tmp.push_back({});
  auto find=[&](UI v,unsigned c){for(UI e=N[v].first;e;e=tmp[e].next)if(tmp[e].byte==c)return tmp[e].dst;return UI(0);};
  U lastlen=0,ct=0,wt=0;
  for(U k=0;k<nr;k++){
   timecheck(start,budget);auto x=rows[k];
   if(x.co!=ct||x.wo!=wt||x.cl<lastlen||x.cl>nc-ct||x.wn>nw-wt||x.wn>256||!x.lambda)throw std::invalid_argument("frozen ordered row");
   ct+=x.cl;wt+=x.wn;lastlen=x.cl;UI v=0;
   for(U j=0;j<x.cl;j++){
    unsigned c=ctx[x.co+j];UI w=find(v,c);
    if(!w){if(N.size()>=UINT32_MAX||tmp.size()>=UINT32_MAX)throw std::length_error("frozen trie IDs");
     w=N.size();Node z;z.depth=N[v].depth+1;N.push_back(z);UI e=tmp.size();tmp.push_back({w,N[v].first,uint8_t(c)});N[v].first=e;N[v].degree++;}
    v=w;
   }
   if(N[v].direct)throw std::invalid_argument("frozen duplicate context");N[v].direct=UI(k+1);
   Row r;r.node=v;r.off=A.size();r.n=x.wn;r.lambda=x.lambda;U g=x.lambda,prev=UINT64_MAX;
   for(U j=0;j<x.wn;j++){auto a=ww[x.wo+j];if(a.byte>=256||!a.ticket||(prev!=UINT64_MAX&&a.byte<=prev))throw std::invalid_argument("frozen row weights");g=std::gcd(g,a.ticket);prev=a.byte;}
   r.lambda/=g;r.den=r.lambda;
   for(U j=0;j<x.wn;j++){auto a=ww[x.wo+j];U u=a.ticket/g;A.push_back({u,uint8_t(a.byte)});r.den+=u;}
   F[k+1]=r;st.maxdepth=std::max(st.maxdepth,x.cl);
  }
  if(ct!=nc||wt!=nw)throw std::invalid_argument("frozen packet trailing");
  // Failure links / selected suffix output. Parent retained row is
  // the longest selected proper suffix, independent of input order
  // within a context-length level.
  N[0].emit=N[0].direct;breadth.reserve(N.size());breadth.push_back(0);
  for(U j=0;j<breadth.size();j++){
   timecheck(start,budget);UI v=breadth[j];
   for(UI e=N[v].first;e;e=tmp[e].next){
    auto a=tmp[e];UI w=a.dst,f=0;
    if(v){f=N[v].fail;UI u=find(f,a.byte);while(f&&!u){f=N[f].fail;u=find(f,a.byte);}f=u;}
    N[w].fail=f;N[w].emit=N[w].direct?N[w].direct:N[f].emit;breadth.push_back(w);
   }
  }
  if(breadth.size()!=N.size())throw std::logic_error("frozen trie breadth");
  E.reserve(tmp.size()-1);
  for(U v=0;v<N.size();v++){
   std::array<Edge,256>a{};U z=0;for(UI e=N[v].first;e;e=tmp[e].next)a[z++]={tmp[e].dst,tmp[e].byte};
   std::sort(a.begin(),a.begin()+z,[](const Edge&a,const Edge&b){return a.byte<b.byte;});N[v].first=UI(E.size());N[v].degree=UI(z);E.insert(E.end(),a.begin(),a.begin()+z);
  }
  peak(W(named())+W(tmp.capacity())*sizeof(TmpEdge));std::vector<TmpEdge>().swap(tmp);
  std::vector<U>depth(nr+1,0);
  for(U j=1;j<F.size();j++){
   auto&r=F[j];r.parent=r.node?N[N[r.node].fail].emit:0;if(r.parent>=j)throw std::logic_error("frozen suffix parent order");
   auto&p=F[r.parent];depth[j]=depth[r.parent]+1;st.maxchain=std::max(st.maxchain,depth[j]);r.bits=checked(W(p.bits)+wb(r.den));
   if(p.D&&r.den<=~W(0)/p.D){r.D=p.D*r.den;inc(st.word_rows);}else inc(st.wide_rows);
  }
  peak(W(named())+W(depth.capacity())*sizeof(U));std::vector<U>().swap(depth);
  chain.reserve(st.maxchain);memo.resize(memo_n);logcache.resize(log_n);peak(named());
  st.rows=nr;st.nodes=N.size();st.edges=E.size();st.weights=A.size();st.memo=memo.size();st.log_cache=logcache.size();st.named=named();st.seconds=elapsed(start);
 }
 UI child(UI v,unsigned c)const{
  auto a=E.begin()+N[v].first,b=a+N[v].degree;auto i=std::lower_bound(a,b,c,[](const Edge&a,unsigned c){return a.byte<c;});return i!=b&&i->byte==c?i->dst:0;
 }
 template<class S>UI step(UI v,unsigned c,S&st,bool use_dense=true)const{
  if(v>=N.size()||c>=256)throw std::invalid_argument("frozen automaton state");
  inc(st.lookups);if(use_dense&&!dense.empty())return dense[U(v)*256+c];UI w=child(v,c);
  while(v&&!w){v=N[v].fail;inc(st.failures);inc(st.lookups);w=child(v,c);}return w;
 }
 void dense_goto(U requested,U Nraw,W extra,double budget,Clock::time_point start){
  if(!dense.empty()||requested==1)return;
  W cells=W(N.size())*256,bytes=cells*sizeof(UI);
  if(requested>2)throw std::invalid_argument("frozen goto route");
  U maxd=0;for(auto x:N)maxd=std::max<U>(maxd,x.degree);
  W sparse=W(2)*Nraw*(wb(maxd)+1);
  if(requested==0&&(cells+Nraw>=sparse||W(named())+bytes+extra>mem))return;
  if(W(named())+bytes+extra>mem||cells>SIZE_MAX/sizeof(UI))throw std::length_error("frozen dense goto cap");
  std::vector<UI>G(size_t(cells),0);
  for(UI v:breadth){timecheck(start,budget);U at=U(v)*256;
   if(v)std::copy_n(G.data()+U(N[v].fail)*256,256,G.data()+at);
   for(U j=N[v].first;j<U(N[v].first)+N[v].degree;j++)G[at+E[j].byte]=E[j].dst;
  }
  dense.swap(G);peak(named());st.dense_bytes=dense.capacity()*sizeof(UI);st.named=named();
 }
 U weight(UI row,unsigned y)const{
  auto&a=F[row];auto i=A.begin()+a.off,b=i+a.n;i=std::lower_bound(i,b,y,[](const Weight&a,unsigned y){return a.byte<y;});
  return i!=b&&i->byte==y?i->ticket:0;
 }
 void path(UI row){if(row>=F.size())throw std::invalid_argument("frozen leaf ID");chain.clear();while(row){chain.push_back(row);row=F[row].parent;}}
 W numerator(UI row,unsigned y){
  if(!F[row].D)throw std::logic_error("frozen wide denominator");path(row);W n=1;
  for(auto i=chain.rbegin();i!=chain.rend();++i){auto&r=F[*i];n=W(r.lambda)*n+W(weight(*i,y))*F[r.parent].D;if(!n||n>r.D)throw std::logic_error("frozen numerator");}
  return n;
 }
 template<class S>R probability(UI row,unsigned y,S&st,bool usememo=true){
  if(row>=F.size()||y>=256)throw std::invalid_argument("frozen row/outcome");U key=U(row)*256+y;Memo*m=usememo&&!memo.empty()?&memo[hash(key)%memo.size()]:nullptr;
  if(m&&m->key==key){inc(st.memo_hits);return m->value;}
  R q;
  if(F[row].D){q=proper(kd(ki(numerator(row,y)),F[row].D));inc(st.exact_word);}
  else{
   path(row);q=rat(one(),1,256);
   for(auto i=chain.rbegin();i!=chain.rend();++i){auto&r=F[*i];q=proper(kd(kp(km(q,r.lambda),ki(weight(*i,y))),r.den));}
   inc(st.wide_interval);
  }
  if(m)*m={key,q};return q;
 }
 std::pair<W,W> loss(UI row,unsigned y,Log&l,Score&st,R*target){
  if(row>=F.size())throw std::invalid_argument("frozen score leaf");
  if(F[row].D){W n=numerator(row,y);inc(st.exact_word);if(target)*target=proper(kd(ki(n),F[row].D));return l.ratio(n,F[row].D);}
  R p=probability(row,y,st);if(target)*target=p;return l.nll(p);
 }
 static Big bigword(W w){Big z=U(w>>64);z<<=64;z+=U(w);return z;}
 Big big_numerator(UI row,unsigned y,U cap,Clock::time_point t,double budget){
  if(F[row].bits>cap)throw std::length_error("frozen exact limb bit cap");path(row);Big n=1,d=256;
  for(auto i=chain.rbegin();i!=chain.rend();++i){timecheck(t,budget);auto&r=F[*i];n=n*r.lambda+d*weight(*i,y);d*=bigword(r.den);}return n;
 }
 U st_plan_chain()const{return this->st.maxchain;}
 int map(UI row,U bitcap,double budget,U available,SessionStats&st){
  if(row>=F.size())throw std::invalid_argument("frozen leaf MAP");auto start=Clock::now();
  W scratch=W(st_plan_chain())*2*sizeof(UI)+sizeof(std::array<R,256>)+256;if(W(named())+scratch>available)return -1;
  std::vector<UI>todo;todo.reserve(st_plan_chain());UI v=row;
  while(F[v].map<0){todo.push_back(v);v=F[v].parent;}
  for(auto p=todo.rbegin();p!=todo.rend();++p){
   timecheck(start,budget);UI j=*p;auto&r=F[j];std::array<bool,256>keep{};keep[F[r.parent].map]=true;
   for(U k=r.off;k<r.off+r.n;k++)keep[A[k].byte]=true;int best=-1;
   if(r.D){W m=0;for(unsigned c=0;c<256;c++)if(keep[c]){W q=numerator(j,c);if(best<0||q>m){m=q;best=int(c);}}inc(st.map_exact_words);}
   else{
    std::array<R,256>P{};for(unsigned c=0;c<256;c++)if(keep[c]){P[c]=probability(j,c,st);if(best<0||cmpS(P[c].lo,P[best].lo)>0)best=c;}
    bool unique=true;for(unsigned c=0;c<256;c++)if(keep[c]&&int(c)!=best&&cmpS(P[best].lo,P[c].hi)<=0)unique=false;
    if(!unique){
     if(r.bits>bitcap||W(named())+scratch+W(6)*((W(r.bits)+7)/8)>available)return -1;Big m;best=-1;
     for(unsigned c=0;c<256;c++)if(keep[c]){auto q=big_numerator(j,c,bitcap,start,budget);if(best<0||q>m){m=std::move(q);best=c;}}inc(st.map_big);
    }
   }
   if(best<0)throw std::logic_error("frozen MAP candidates");r.map=best;
  }return F[row].map;
 }
 static W draw(std::mt19937_64&r,W n){
  if(!n)throw std::logic_error("frozen sampler");U k=wb(n-1);if(!k)return 0;
  for(;;){W x=k<=64?W(r()):W(r())<<64|r();if(k<128)x&=(W(1)<<k)-1;if(x<n)return x;}
 }
 unsigned sample(UI row,std::mt19937_64&r)const{
  if(row>=F.size())throw std::invalid_argument("frozen sampler row");
  while(row){auto&q=F[row];W z=draw(r,q.den);if(z<q.lambda){row=q.parent;continue;}z-=q.lambda;
   for(U j=q.off;j<q.off+q.n;j++){if(z<A[j].ticket)return A[j].byte;z-=A[j].ticket;}throw std::logic_error("frozen sampler row sum");}
  return unsigned(r()&255);
 }
 struct Event{U key,pos;};
 Score score(const uint8_t*raw,U n,const U*docs,U nd,const UI*inputids,UI*outids,R*target,U cpbytes,unsigned ticks,U memory,double budget,int route,int goto_route){
  auto start=Clock::now();if(n&&!raw||!docs||!nd||docs[0]||docs[nd]!=n||route<0||route>3||goto_route<0||goto_route>2||memory>mem)throw std::invalid_argument("frozen score ABI");
  for(U j=0;j<nd;j++)if(docs[j]>docs[j+1])throw std::invalid_argument("frozen document offsets");
  if(!ticks||ticks>55)throw std::invalid_argument("frozen score ticks");
  if(logp!=ticks){std::fill(logcache.begin(),logcache.end(),LogSlot{});logp=ticks;}
  W external=W(n)+W(nd+1)*sizeof(U)+(inputids?W(n)*sizeof(UI):0)+(outids?W(n)*sizeof(UI):0)+(target?W(n)*sizeof(R):0);
  if(W(named())+external>memory)throw std::length_error("frozen score external payload");
  // Goto representation changes only execution, never the frozen law.
  if(!inputids&&dense.empty()&&goto_route!=1){
   W bytes=W(N.size())*256*sizeof(UI);
   if(goto_route==2||W(named())+external+bytes<=memory){
    if(W(named())+external+bytes>memory)throw std::length_error("frozen score goto payload");
    dense_goto(goto_route,n,external,budget,start);
   }
  }
  if(W(named())+external>memory)throw std::length_error("frozen actual goto/packet cap");
  Score st;st.ticks=ticks;st.events=n;st.docs=nd;st.goto_dense=goto_route!=1&&!dense.empty();W available=W(memory)-named()-external,cells=W(F.size())*256,dbytes=cells*(sizeof(U)+(target?sizeof(R):0));
  U evsize=target?sizeof(Event):sizeof(U),cap=U(std::min<W>(n,available/evsize));
  int chosen=route;
  if(!chosen){if(dbytes<=available&&dbytes<=SIZE_MAX&&cells<=W(n)*std::max<U>(1,wb(n)))chosen=1;else if(cap>=2)chosen=2;else chosen=3;}
  if(chosen==1&&(dbytes>available||dbytes>SIZE_MAX)||chosen==2&&n&&!cap)throw std::length_error("frozen score route cap");
  st.route=chosen;st.named_scratch=checked(external+(chosen==1?dbytes:chosen==2?W(cap)*evsize:0));st.prepare=elapsed(start);
  Log l(ticks,logcache,st);W lo=0,hi=0;UI state=0;U doc=0;
  auto event=[&](U i){while(doc<nd&&i==docs[doc]){state=0;++doc;}UI r=inputids?inputids[i]:N[state].emit;
   if(r>=F.size())throw std::invalid_argument("frozen external leaf ID");if(outids)outids[i]=r;if(!inputids)state=step(state,raw[i],st,st.goto_dense);return U(r)*256+raw[i];};
  auto addloss=[&](U key,U count,R*out){auto z=loss(UI(key>>8),unsigned(key&255),l,st,out);lo=add(lo,mul(z.first,count));hi=add(hi,mul(z.second,count));inc(st.pairs);};
  auto scanstart=Clock::now();
  if(chosen==1){
   std::vector<U>H(size_t(cells),0);if(W(H.capacity())*sizeof(U)>available)throw std::length_error("frozen actual histogram cap");
   for(U i=0;i<n;i++){if((i&65535)==0)timecheck(start,budget);++H[event(i)];}
   st.scan=elapsed(scanstart);auto qtime=Clock::now();std::vector<R>P;if(target)P.resize(size_t(cells));W scratch=W(H.capacity())*sizeof(U)+W(P.capacity())*sizeof(R);if(scratch>available)throw std::length_error("frozen actual probability table cap");st.named_scratch=checked(external+scratch);
   for(U j=0;j<H.size();j++)if(H[j]){timecheck(start,budget);addloss(j,H[j],target?&P[j]:nullptr);}
   if(target){state=0;doc=0;for(U i=0;i<n;i++){if((i&65535)==0)timecheck(start,budget);U k=outids?(U(outids[i])*256+raw[i]):event(i);target[i]=P[k];}}
   st.score=elapsed(qtime);st.chunks=n?1:0;
  }else if(chosen==2){
   std::vector<Event>V;std::vector<U>K;if(target)V.reserve(cap);else K.reserve(cap);W scratch=W(V.capacity())*sizeof(Event)+W(K.capacity())*sizeof(U);if(scratch>available)throw std::length_error("frozen actual event buffer cap");st.named_scratch=checked(external+scratch);
   for(U a=0;a<n;){timecheck(start,budget);U b=std::min<U>(n-a,cap)+a;auto ts=Clock::now();
    if(target){
     V.clear();for(U i=a;i<b;i++){if((i&65535)==0)timecheck(start,budget);V.push_back({event(i),i});}std::sort(V.begin(),V.end(),[](const Event&a,const Event&b){return a.key<b.key;});
     st.scan+=elapsed(ts);auto qt=Clock::now();for(U j=0;j<V.size();){timecheck(start,budget);U k=j+1;while(k<V.size()&&V[k].key==V[j].key)++k;R p;addloss(V[j].key,k-j,&p);for(U x=j;x<k;x++)target[V[x].pos]=p;j=k;}st.score+=elapsed(qt);
    }else{
     K.clear();for(U i=a;i<b;i++){if((i&65535)==0)timecheck(start,budget);K.push_back(event(i));}std::sort(K.begin(),K.end());
     st.scan+=elapsed(ts);auto qt=Clock::now();for(U j=0;j<K.size();){timecheck(start,budget);U k=j+1;while(k<K.size()&&K[k]==K[j])++k;addloss(K[j],k-j,nullptr);j=k;}st.score+=elapsed(qt);
    }a=b;++st.chunks;
   }
  }else{
   for(U i=0;i<n;i++){if((i&4095)==0)timecheck(start,budget);addloss(event(i),1,target?target+i:nullptr);}st.score=elapsed(scanstart);st.chunks=n?1:0;
  }
  timecheck(start,budget);W fee=mul(W(cpbytes)*8,W(1)<<ticks);st.raw_lo=word(lo);st.raw_hi=word(hi);st.paid_lo=word(add(lo,fee));st.paid_hi=word(add(hi,fee));st.total=elapsed(start);return st;
 }
};
struct Session{Model*M;UI state=0;SessionStats st;std::mt19937_64 rng;Session(Model*m,U seed):M(m),rng(seed){}};
extern "C" void* fng_new(const void*ctx,U nc,const InRow*r,U nr,const InWeight*w,U nw,U memory,U memo,U logcache,double seconds,Plan*out,int*rc)noexcept{
 try{if(!out||!rc)return nullptr;*rc=2; W packet=W(nc)+W(nr)*sizeof(InRow)+W(nw)*sizeof(InWeight);if(packet>=memory)return nullptr;
  auto p=std::make_unique<Model>(static_cast<const uint8_t*>(ctx),nc,r,nr,w,nw,U(W(memory)-packet),memo,logcache,seconds);p->mem=memory;p->st.peak_named=checked(W(p->st.peak_named)+packet);*out=p->st;*rc=0;return p.release();}
 catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" void fng_free(void*p)noexcept{delete static_cast<Model*>(p);}
extern "C" int fng_plan(void*p,Plan*out)noexcept{try{auto&m=*static_cast<Model*>(p);*out=m.st;out->named=m.named();return 0;}catch(...){return 2;}}
extern "C" int fng_score(void*p,const void*raw,U n,const U*docs,U nd,const UI*ids,UI*outids,R*target,U cpbytes,unsigned ticks,U memory,double seconds,int route,int go,Score*out)noexcept{
 try{*out=static_cast<Model*>(p)->score(static_cast<const uint8_t*>(raw),n,docs,nd,ids,outids,target,cpbytes,ticks,memory,seconds,route,go);return 0;}catch(...){return 2;}
}
extern "C" void* fng_session(void*p,U seed)noexcept{try{auto*m=static_cast<Model*>(p);if(!m||W(m->named())+sizeof(Session)>m->mem)return nullptr;return new Session(m,seed);}catch(...){return nullptr;}}
extern "C" void fng_session_free(void*p)noexcept{delete static_cast<Session*>(p);}
extern "C" int fng_session_reset(void*p)noexcept{try{static_cast<Session*>(p)->state=0;return 0;}catch(...){return 2;}}
extern "C" int fng_session_leaf(void*p,UI*out)noexcept{try{auto&s=*static_cast<Session*>(p);*out=s.M->N[s.state].emit;return 0;}catch(...){return 2;}}
extern "C" int fng_session_probability(void*p,unsigned c,R*out)noexcept{try{auto&s=*static_cast<Session*>(p);*out=s.M->probability(s.M->N[s.state].emit,c,s.st);return 0;}catch(...){return 2;}}
extern "C" int fng_session_weights(void*p,R*out)noexcept{try{auto&s=*static_cast<Session*>(p);if(W(s.M->named())+sizeof(Session)+256*sizeof(R)>s.M->mem)return 2;for(unsigned c=0;c<256;c++)out[c]=s.M->probability(s.M->N[s.state].emit,c,s.st);return 0;}catch(...){return 2;}}
extern "C" int fng_session_greedy(void*p,U bitcap,double budget,int*out)noexcept{try{auto&s=*static_cast<Session*>(p);*out=s.M->map(s.M->N[s.state].emit,bitcap,budget,s.M->mem-sizeof(Session),s.st);return 0;}catch(...){return 2;}}
extern "C" int fng_session_sample(void*p,unsigned*out)noexcept{try{auto&s=*static_cast<Session*>(p);*out=s.M->sample(s.M->N[s.state].emit,s.rng);return 0;}catch(...){return 2;}}
extern "C" int fng_session_observe(void*p,unsigned c,R*out)noexcept{try{auto&s=*static_cast<Session*>(p);*out=s.M->probability(s.M->N[s.state].emit,c,s.st);s.state=s.M->step(s.state,c,s.st);inc(s.st.bytes);return 0;}catch(...){return 2;}}
extern "C" int fng_session_stats(void*p,SessionStats*out)noexcept{try{*out=static_cast<Session*>(p)->st;return 0;}catch(...){return 2;}}
extern "C" int fng_leaf_probability(void*p,UI row,unsigned c,R*out)noexcept{try{SessionStats s;*out=static_cast<Model*>(p)->probability(row,c,s);return 0;}catch(...){return 2;}}
extern "C" int fng_leaf_exact_word(void*p,UI row,unsigned c,Word*out)noexcept{try{auto&m=*static_cast<Model*>(p);if(row>=m.F.size()||!m.F[row].D||c>=256)return 3;out[0]=word(m.numerator(row,c));out[1]=word(m.F[row].D);return 0;}catch(...){return 2;}}
} // namespace frozen_context
