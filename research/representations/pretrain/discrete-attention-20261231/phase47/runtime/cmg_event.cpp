// Exact observed-prefix event scheduler for CMG1.
// Include the independently audited native streaming kernel; no new model.
#include "cmg_factor.cpp"
#include <chrono>
namespace eventprefill {
using Q=mpq_class;
struct ReadyKey{size_t t;std::vector<std::string>b;bool operator==(const ReadyKey&o)const{return t==o.t&&b==o.b;}};
struct RH{size_t operator()(const ReadyKey&k)const{size_t z=k.t;for(auto&s:k.b)z^=std::hash<std::string>{}(s)+0x9e3779b9+(z<<6)+(z>>2);return z;}};
using RT=std::unordered_map<ReadyKey,Q,RH>;
using PT=std::unordered_map<Key,Q,KH>;
struct ES{L launches=0,dead_launches=0,ready_visits=0,ready_adds=0,ready_merges=0,fused_visits=0,possible_delay_slots=0,match_probes=0,matched=0,ratios=0,ratio_bytes=0,pending_adds=0,arrival_adds=0,base_bytes=0;
 size_t peak_ready=0,peak_pending=0,peak_active=0,max_local_rat_bits=0,max_global_bits=0,base_payload_lower=0;double base_s=0,chart_s=0;};
static double secs(std::chrono::steady_clock::time_point t){return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
static Q rat(const Z&n,const Z&d){Q q(n,d);q.canonicalize();return q;}
static void sizecheck(size_t n,size_t c){if(c&&n>c)throw std::runtime_error("event key cap");}
static void live(const Model&m,U i,std::vector<std::string>&b){for(U j=0;j<m.K;j++)if(!m.after[i][j])b[j].clear();}
struct Out{
 size_t s=0,last=0;std::vector<Q>A;PT P;
 explicit Out(size_t t,size_t h):s(t),last(t),A(h+1){}
};
struct Context{
 Dec&d;std::vector<Rat>B;std::array<std::vector<size_t>,256>pos;ES e;size_t n,H;
 explicit Context(Dec&z,size_t nn):d(z),n(nn),H(0){
  need(d.m.ops.empty()||d.m.M<=SIZE_MAX/d.m.ops.size(),"macro duration");H=d.m.ops.size()*size_t(d.m.M);
 }
 const Model&m()const{return d.m;}
 void base(const uint8_t*x){
  auto t=std::chrono::steady_clock::now();
  d.raw.reserve(n);if(!m().ops.empty())B.reserve(n);
  size_t co=0;
  for(size_t i=0;i<n;i++){
   U y=x[i];if(!m().ops.empty()){
    Rat z=d.base.scalar(d.raw,y);co+=bits(z.n)+bits(z.d);B.push_back(std::move(z));pos[y].push_back(i);
   }
   d.raw.push_back(uint8_t(y));d.base.observe(d.raw,i);e.base_bytes++;
  }
  e.base_payload_lower=(co+7)/8;e.base_s=secs(t);
 }
 bool gate(size_t t)const{return m().g&&t>=m().suffix.size()&&(m().suffix.empty()||std::memcmp(d.raw.data()+t-m().suffix.size(),m().suffix.data(),m().suffix.size())==0);}
 Q ratio(size_t t,size_t len){
  e.ratios++;e.ratio_bytes+=len;Q q=1;
  for(size_t j=t;j<t+len;j++)q*=rat(B[j].d,B[j].n);
  return q;
 }
 void metric(const Q&q){e.max_local_rat_bits=std::max({e.max_local_rat_bits,bits(q.get_num()),bits(q.get_den())});}
 void add(RT&T,ReadyKey k,const Q&q){
  if(q==0)return;auto[it,ins]=T.try_emplace(std::move(k),q);if(!ins){it->second+=q;e.ready_merges++;}
  e.ready_adds++;metric(it->second);sizecheck(T.size(),d.cap);e.peak_ready=std::max(e.peak_ready,T.size());
 }
 void pending(Out&o,Key k,const Q&q){
  if(q==0)return;auto[it,ins]=o.P.try_emplace(std::move(k),q);if(!ins)it->second+=q;
  e.pending_adds++;metric(it->second);sizecheck(o.P.size(),d.cap);e.peak_pending=std::max(e.peak_pending,o.P.size());
 }
 void next(Out&o,RT&T,U i,size_t t,std::vector<std::string>b,const Q&q){
  if(i==m().ops.size()){
   need(t-o.s<o.A.size(),"arrival horizon");o.A[t-o.s]+=q;e.arrival_adds++;o.last=std::max(o.last,t);metric(o.A[t-o.s]);
  }else add(T,ReadyKey{t,std::move(b)},q);
 }
 std::string output(U i,const std::vector<std::string>&b)const{
  auto&o=m().ops[i];need(!o.first&&!b[o.v].empty(),"bound output");
  std::string z=b[o.v];if(o.rev)std::reverse(z.begin(),z.end());return z;
 }
 void certain(Out&o,RT&T,U i,size_t t,const std::vector<std::string>&b,const std::string&z,const Q&w){
  need(t<=n&&!z.empty(),"event cursor/output");
  size_t k=std::min(z.size(),n-t);e.match_probes++;
  if(k&&std::memcmp(d.raw.data()+t,z.data(),k))return;
  e.matched++;Q q=w*ratio(t,k);
  if(k<z.size())pending(o,Key{i,U(k),b},q);
  else{auto v=b;live(m(),i,v);next(o,T,i+1,t+k,std::move(v),q);}
 }
 Out launch(size_t s){
  Out O(s,std::min(H,n-s));e.launches++;RT R;add(R,ReadyKey{s,std::vector<std::string>(m().K)},Q(1));
  for(U i=0;i<m().ops.size()&&!R.empty();){
   RT T;auto&op=m().ops[i];
   // Fuse dead first-draw duration with immediately following known emission.
   // No learned or hand-selected content features: only static liveness and
   // type of next instruction. Candidate starts indexed by actual first byte.
   bool fuse=op.first&&!m().after[i][op.v]&&i+1<m().ops.size()&&!m().ops[i+1].first;
   for(auto&[k,w]:R){
    e.ready_visits++;need(k.t<=n,"ready cursor");
    if(!op.first){auto z=output(i,k.b);certain(O,T,i,k.t,k.b,z,w);continue;}
    Q q=w/m().M;size_t maxlen=std::min<size_t>(m().M,n-k.t);
    if(n-k.t<m().M)pending(O,Key{i,U(n-k.t),k.b},q);
    if(fuse){
     e.fused_visits++;e.possible_delay_slots+=maxlen;
     auto b=k.b;live(m(),i,b);std::string z=output(i+1,b);size_t lo=k.t+1,hi=k.t+maxlen;
     if(lo<=hi){
      auto&v=pos[uint8_t(z[0])];auto it=std::lower_bound(v.begin(),v.end(),lo);
      for(;it!=v.end()&&*it<=hi;it++)certain(O,T,i+1,*it,b,z,q);
      // A completed dead draw ending exactly at the observed boundary has
      // zero consumed bytes of the next known emission: always a strict prefix.
      if(hi==n)certain(O,T,i+1,n,b,z,q);
     }
    }else for(size_t l=1;l<=maxlen;l++){
     auto b=k.b;if(m().after[i][op.v])b[op.v]=std::string((const char*)d.raw.data()+k.t,l);
     live(m(),i,b);next(O,T,i+1,k.t+l,std::move(b),q);
    }
   }
   R=std::move(T);i+=fuse?2:1;
  }
  return O;
 }
 static Local materialize(const Model&m,const PT&P){
  Local L(m);L.W.clear();L.D=1;
  for(auto&[k,w]:P)L.D=lcm(L.D,w.get_den());
  for(auto&[k,w]:P)L.W.emplace(k,w.get_num()*(L.D/w.get_den()));return L;
 }
 struct Active{Z w;Out o;Active(Z a,Out&&b):w(std::move(a)),o(std::move(b)){}};
 void chart(){
  auto time0=std::chrono::steady_clock::now();if(m().ops.empty()){e.chart_s=secs(time0);return;}
  std::vector<Active>V;Z N=1;
  for(size_t t=0;t<n;t++){
   Z ordinary=N;
   if(gate(t)){
    ordinary*=256-m().g;for(auto&v:V)v.w*=256;
    auto O=launch(t);
    if(O.last>t||!O.P.empty())V.emplace_back(N*m().g,std::move(O));else e.dead_launches++;
   }
   Z L=1;for(auto&v:V){size_t x=t+1-v.o.s;if(x<v.o.A.size()&&v.o.A[x]!=0)L=lcm(L,v.o.A[x].get_den());}
   Z n0=ordinary*L;std::vector<Active>W;W.reserve(V.size());
   for(auto&v:V){
    size_t x=t+1-v.o.s;if(x<v.o.A.size()&&v.o.A[x]!=0){auto&q=v.o.A[x];n0+=v.w*q.get_num()*(L/q.get_den());}
    if(v.o.last>t+1||!v.o.P.empty()){v.w*=L;W.push_back(std::move(v));}
   }
   Z g=n0;for(auto&v:W){if(g==1)break;g=gcd(g,v.w);}need(g>0,"event boundary");if(g!=1){n0/=g;for(auto&v:W)v.w/=g;}
   N=std::move(n0);V=std::move(W);e.max_global_bits=std::max(e.max_global_bits,bits(N));
   for(auto&v:V)e.max_global_bits=std::max(e.max_global_bits,bits(v.w));e.peak_active=std::max(e.peak_active,V.size());
  }
  // Seed unchanged streaming representation. A launch with no future
  // completion/strict pending was eliminated only for this known prefill.
  d.N=std::move(N);size_t tot=0;
  for(auto&v:V)if(!v.o.P.empty()){
   d.L0.emplace_back(v.w,m());d.L0.back().l=materialize(m(),v.o.P);tot+=d.L0.back().l.W.size();sizecheck(tot,d.cap);
  }
  d.cache.reset();d.Bcache.reset();d.s.steps=n;d.metrics();e.chart_s=secs(time0);
 }
 std::string stats()const{
  std::ostringstream o;o<<"{";
  o<<"\"base_s\":"<<e.base_s<<",\"chart_s\":"<<e.chart_s<<",\"launches\":"<<e.launches<<",\"dead_launches\":"<<e.dead_launches
   <<",\"ready_visits\":"<<e.ready_visits<<",\"ready_adds\":"<<e.ready_adds<<",\"ready_merges\":"<<e.ready_merges<<",\"fused_visits\":"<<e.fused_visits
   <<",\"possible_delay_slots\":"<<e.possible_delay_slots<<",\"match_probes\":"<<e.match_probes<<",\"matched\":"<<e.matched<<",\"ratios\":"<<e.ratios<<",\"ratio_bytes\":"<<e.ratio_bytes
   <<",\"pending_adds\":"<<e.pending_adds<<",\"arrival_adds\":"<<e.arrival_adds<<",\"base_bytes\":"<<e.base_bytes<<",\"peak_ready\":"<<e.peak_ready
   <<",\"peak_local_pending\":"<<e.peak_pending<<",\"peak_active\":"<<e.peak_active<<",\"max_local_rat_bits\":"<<e.max_local_rat_bits
   <<",\"max_global_bits\":"<<e.max_global_bits<<",\"base_rational_payload_lower\":"<<e.base_payload_lower<<"}";return o.str();
 }
};
}
extern "C" char* cmg_event_prefill(void*p,const uint8_t*x,size_t n){
 try{auto&d=*(Dec*)p;need(d.raw.empty()&&d.L0.empty()&&d.N==1&&d.base.r.size()==2,"fresh prefix only");
 eventprefill::Context a(d,n);a.base(x);a.chart();return copystr(a.stats());}catch(...){return nullptr;}
}
