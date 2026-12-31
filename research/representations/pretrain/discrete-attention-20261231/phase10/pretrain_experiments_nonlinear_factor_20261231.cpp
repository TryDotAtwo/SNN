// General nonlinear low-bit independent operator cells, factorized binary log-odds head.
// Build controls_lib.hpp from audited controls.cpp by renaming its final int main to int controls_main.
#include "controls_lib.hpp"
#include <map>
#include <set>
#include <iomanip>
struct Spec{
 uint8_t type=0,b=1,k=0,op=0,lag=0,arg=0; // 0 recurrent,1 constant,2 lag bit,3 lag eq
 vector<pair<uint8_t,uint8_t>> edits;
 size_t bytes()const{return type==0?10+2*edits.size():type==1?5:7;}
 bool operator==(const Spec&)const=default;
};
struct FRow{uint16_t c;int8_t w;};
struct Feature{Spec s;vector<FRow> rows;size_t bytes()const{return s.bytes()+3*rows.size();}};
using Plane=vector<uint64_t>;
void setbit(Plane&p,size_t i){p[i/64]|=1ULL<<(i%64);}
int stepstate(int h,int q,int op){
 switch(op){
 case 0:return h;case 1:return min(q,h+1);case 2:return max(0,h-1);
 case 3:return 0;case 4:return q;case 5:return q-h;case 6:return h/2;
 default:throw runtime_error("op");
 }
}
Plane activate(const Spec&s,const vector<uint8_t>&raw){
 Plane p((raw.size()+63)/64);int h=0,q=(1<<s.b)-1;
 array<uint8_t,256> ops;ops.fill(s.op);for(auto [x,a]:s.edits)ops[x]=a;
 for(size_t i=0;i<raw.size();i++){
  if(i%DOC==0)h=0;bool v=false;
  if(s.type==0){v=(h>>s.k)&1;h=stepstate(h,q,ops[raw[i]]);}
  else if(s.type==1)v=true;
  else if(i%DOC>=s.lag){int x=raw[i-s.lag];v=s.type==2?((x>>s.arg)&1):(x==s.arg);}
  if(v)setbit(p,i);
 }
 return p;
}
template<class F>inline void active(const Plane&p,F f){for(size_t j=0;j<p.size();j++){uint64_t w=p[j];while(w){int k=countr_zero(w);f(64*j+k);w&=w-1;}}}
string fspec(const Spec&s){ostringstream o;o<<"type="<<int(s.type);if(s.type==0){o<<" b="<<int(s.b)<<" k="<<int(s.k)<<" default="<<int(s.op)<<" overrides";for(auto [x,a]:s.edits)o<<" "<<int(x)<<":"<<int(a);}else{o<<" lag="<<int(s.lag)<<" arg="<<int(s.arg);}return o.str();}
double lz(int q,int e){ // log2((256-q) + q*2^e), stable for any finite exponent
 double a=log2(256.0-q),b=log2(double(q))+e;
 double m=max(a,b);return m+log2(1+exp2(min(a,b)-m));
}
double bitloss(int q,int e,int y){return lz(q,e)-(y?(log2(double(q))+e):log2(256.0-q));}
using OddsTape=vector<array<int16_t,8>>;
using TicketTape=vector<array<uint8_t,8>>;
TicketTape base_tickets(const Data&d,const Base&b,const Tout&tree){
 unordered_map<uint64_t,uint8_t> rows;for(auto r:tree.rows)rows[tkey(r.c,r.k,r.path)]=r.q;
 TicketTape t(d.raw.size());
 for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){
  int c=d.ctx[i][j],q=b.q1[c];uint32_t p=0;int k=0;
  for(int dist=2;dist<=5&&dist<=int(i%DOC);dist++){
   p|=uint32_t(d.raw[i-dist])<<(8*k);k++;auto it=rows.find(tkey(c,k,p));if(it!=rows.end())q=it->second;
  }t[i][j]=q;
 }return t;
}
double rawloss(const Data&d,const TicketTape&q,const OddsTape&e,int count){
 vector<array<double,2>> L(256*size_t(2*count+1));auto idx=[&](int q,int e){return size_t(q)*(2*count+1)+e+count;};
 for(int a=1;a<256;a++)for(int x=-count;x<=count;x++){auto &z=L[idx(a,x)];for(int y=0;y<2;y++)z[y]=bitloss(a,x,y);}
 double n=0;for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++)n+=L[idx(q[i][j],e[i][j])][d.y[i][j]];
 return n;
}
void applyfeature(const Data&d,OddsTape&e,const Spec&s,const vector<FRow>&rows,int sign){
 vector<int8_t> w(NC);for(auto r:rows)w[r.c]=r.w;auto p=activate(s,d.raw);
 active(p,[&](size_t i){for(int j=0;j<8;j++)e[i][j]+=sign*w[d.ctx[i][j]];});
}
struct DeltaEval{
 const Data&d;vector<array<double,8>> plus,minus;vector<double> gp,gm;
 uint64_t calls=0,activebyte=0;
 DeltaEval(const Data&d,const TicketTape&q,const OddsTape&e,int count):d(d),plus(d.raw.size()),minus(d.raw.size()),gp(NC),gm(NC){
  struct D{double p,m;};vector<array<D,2>> table(256*size_t(2*count+1));auto ix=[&](int a,int b){return size_t(a)*(2*count+1)+b+count;};
  for(int a=1;a<256;a++)for(int b=-count;b<=count;b++)for(int y=0;y<2;y++){
    auto&x=table[ix(a,b)][y];double base=bitloss(a,b,y);x={bitloss(a,b+1,y)-base,bitloss(a,b-1,y)-base};
  }
  for(size_t i=0;i<d.raw.size();i++)for(int j=0;j<8;j++){auto z=table[ix(q[i][j],e[i][j])][d.y[i][j]];plus[i][j]=z.p;minus[i][j]=z.m;}
 }
 struct Eval{double rawgain=0,netrow=0;size_t nrows=0;vector<FRow> rows;};
 Eval score(const Plane&p,bool save=false){
  calls++;fill(gp.begin(),gp.end(),0);fill(gm.begin(),gm.end(),0);
  active(p,[&](size_t i){activebyte++;for(int j=0;j<8;j++){auto c=d.ctx[i][j];gp[c]+=plus[i][j];gm[c]+=minus[i][j];}});
  Eval z;for(int c=0;c<NC;c++){
   double gain=-min(gp[c],gm[c]);if(gain>24){z.rawgain+=gain;z.netrow+=gain-24;z.nrows++;if(save)z.rows.push_back({uint16_t(c),int8_t(gp[c]<=gm[c]?1:-1)});}
  }return z;
 }
 double actual_net(const Plane&p,const vector<FRow>&rows){
  vector<int8_t> w(NC);for(auto r:rows)w[r.c]=r.w;double gain=0;
  active(p,[&](size_t i){for(int j=0;j<8;j++){int q=w[d.ctx[i][j]];if(q)gain-=(q>0?plus[i][j]:minus[i][j]);}});
  return gain-24*rows.size();
 }
};
uint64_t hashplane(const Plane&p){
 uint64_t h=0xcbf29ce484222325ULL;for(auto w:p){h^=w;h*=0x100000001b3ULL;}return h;
}
struct CacheEntry{Plane p;double net;};
struct Sweep{
 DeltaEval&e;const vector<uint8_t>&raw;unordered_map<uint64_t,vector<CacheEntry>> cache;
 uint64_t proposals=0,hits=0,bytes_payload=0;bool timed=false;
 Sweep(DeltaEval&e):e(e),raw(e.d.raw){}
 double evaluate(const Spec&s){
  proposals++;auto p=activate(s,raw);auto key=hashplane(p);auto&bucket=cache[key];
  for(auto&x:bucket)if(x.p==p){hits++;return x.net-8*s.bytes();}
  auto a=e.score(p,false);bytes_payload+=p.size()*sizeof(uint64_t);bucket.push_back({move(p),a.netrow});
  return a.netrow-8*s.bytes();
 }
};
void setop(Spec&s,int x,int op){
 auto it=lower_bound(s.edits.begin(),s.edits.end(),pair<uint8_t,uint8_t>(x,0),[](auto a,auto b){return a.first<b.first;});
 if(it!=s.edits.end()&&it->first==x){if(op==s.op)s.edits.erase(it);else it->second=op;}
 else if(op!=s.op)s.edits.insert(it,{uint8_t(x),uint8_t(op)});
}
vector<uint8_t> alphabet(const Data&d){set<uint8_t>a(d.raw.begin(),d.raw.end());return vector<uint8_t>(a.begin(),a.end());}
struct Fitted{vector<Feature> features;double loss;size_t bytes;uint64_t proposals=0,cachehits=0,evals=0,activebyte=0,maxcache=0;double sec=0;bool timed=false;};
size_t fbytes(size_t n,const vector<Feature>&f){if(f.empty())return n;size_t a=n+10;for(auto &x:f)a+=x.bytes();return a;}
void writemodel(const string&p,const vector<uint8_t>&tree,const vector<Feature>&f){
 ofstream o(p,ios::binary);
 if(f.empty()){for(auto x:tree)put(o,x,1);return;}
 o.write("SBF1",4);put(o,tree.size(),4);for(auto x:tree)put(o,x,1);put(o,f.size(),2);
 for(auto&a:f){auto s=a.s;put(o,s.type,1);
  if(s.type==0){put(o,s.b,1);put(o,s.k,1);put(o,s.op,1);put(o,s.edits.size(),2);for(auto [x,z]:s.edits){put(o,x,1);put(o,z,1);}}
  else if(s.type>=2){put(o,s.lag,1);put(o,s.arg,1);}
  put(o,a.rows.size(),4);for(auto r:a.rows){put(o,r.c,2);put(o,uint8_t(r.w),1);}
 }
}
Fitted fitfeatures(const Data&d,const TicketTape&q,size_t background_bytes,int kind,double limit){
 auto st=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-st).count();};
 Fitted out;OddsTape e(d.raw.size());out.loss=rawloss(d,q,e,0);auto a=alphabet(d);
 auto absorb=[&](const Sweep&sw){out.proposals+=sw.proposals;out.cachehits+=sw.hits;out.maxcache=max(out.maxcache,sw.bytes_payload);out.timed|=sw.timed;};
 auto editsearch=[&](const Spec&start,DeltaEval&eval,double startnet)->pair<Spec,double>{
  Spec winner=start;double gain=startnet;bool more=true;
  while(more&&sec()<limit){
   more=false;Spec base=winner;Sweep sw(eval);
   auto tryone=[&](const Spec&s){if(sec()>=limit){sw.timed=true;return;}double g=sw.evaluate(s);if(g>gain){winner=s;gain=g;more=true;}};
   if(base.type==0){
    for(int b=1;b<=8&&!sw.timed;b++)for(int k=0;k<b&&!sw.timed;k++){Spec s=base;s.b=b;s.k=k;tryone(s);}
    for(uint8_t x:a)for(int op=0;op<7&&!sw.timed;op++){Spec s=base;setop(s,x,op);if(!(s==base))tryone(s);}
    for(int op=0;op<7&&!sw.timed;op++)if(op!=base.op){Spec s=base;s.op=op;s.edits.erase(remove_if(s.edits.begin(),s.edits.end(),[&](auto x){return x.second==op;}),s.edits.end());tryone(s);}
   }else if(base.type>=2){
    for(int lag=1;lag<=5&&!sw.timed;lag++){Spec s=base;s.lag=lag;tryone(s);}
   }
   absorb(sw);if(sw.timed)break;
  }return {winner,gain};
 };
 while(sec()<limit&&out.features.size()<32767){
  DeltaEval ev(d,q,e,out.features.size());Spec best;double net=0;bool any=false;Sweep sw(ev);
  auto propose=[&](const Spec&s){if(sec()>=limit){sw.timed=true;return;}double g=sw.evaluate(s);
   if(g>net){best=s;net=g;any=true;}};
  if(kind==0){ // recurrent canonical births balanced across observed symbols and widths
   for(int b=1;b<=8&&!sw.timed;b++){
    for(int k=0;k<b&&!sw.timed;k++){Spec s;s.b=b;s.k=k;s.op=1;propose(s);}
    for(int k=0;k<b&&!sw.timed;k++)for(uint8_t x:a){
     if(sw.timed)break;
     Spec rec;rec.b=b;rec.k=k;rec.op=1;rec.edits={{x,3}};propose(rec);
     Spec cnt;cnt.b=b;cnt.k=k;cnt.op=0;cnt.edits={{x,1}};if(!sw.timed)propose(cnt);
    }
   }
  }else{
   Spec c;c.type=1;propose(c);
   for(int lag=1;lag<=5&&!sw.timed;lag++){
    for(int bit=0;bit<8&&!sw.timed;bit++){Spec s;s.type=2;s.lag=lag;s.arg=bit;propose(s);}
    for(uint8_t x:a){if(sw.timed)break;Spec s;s.type=3;s.lag=lag;s.arg=x;propose(s);}
   }
  }
  absorb(sw);out.evals+=ev.calls;out.activebyte+=ev.activebyte;
  // release plane cache before local sweeps.
  sw.cache.clear();sw.cache.rehash(0);
  double entry=!out.features.empty()?0:80; // wrapper frame 10 bytes only when first feature exists.
  if(!any||net<=entry)break;
  uint64_t eval0=ev.calls,active0=ev.activebyte;
  auto [s,g]=editsearch(best,ev,net);auto er=ev.score(activate(s,d.raw),true);
  if(g<=entry||er.rows.empty())throw runtime_error("inconsistent candidate");
  applyfeature(d,e,s,er.rows,1);out.features.push_back({s,move(er.rows)});
  double old=out.loss;out.loss=rawloss(d,q,e,out.features.size());
  size_t oldbytes=fbytes(background_bytes,vector<Feature>(out.features.begin(),out.features.end()-1));size_t now=fbytes(background_bytes,out.features);
  if(out.loss+8*now>=old+8*oldbytes)throw runtime_error("nonmonotone accepted full replay");
  cout<<"FACCEPT kind="<<kind<<" n="<<out.features.size()<<" nll="<<out.loss<<" bytes="<<now<<" net="<<old+8*oldbytes-out.loss-8*now<<" time="<<sec()<<" "<<fspec(s)<<" rows="<<out.features.back().rows.size()<<"\n"<<flush;
  out.evals+=ev.calls-eval0;out.activebyte+=ev.activebyte-active0;
  if(sec()>=limit)break;
  // One full sweep over all existing features if resources remain, including re-fit/removal.
  for(size_t j=0;j+1<out.features.size()&&sec()<limit;){
   auto oldf=out.features[j];applyfeature(d,e,oldf.s,oldf.rows,-1);
   DeltaEval re(d,q,e,out.features.size()-1);
   double oldnet=re.actual_net(activate(oldf.s,d.raw),oldf.rows)-8*oldf.s.bytes();
   auto exact=re.score(activate(oldf.s,d.raw),true);double net0=exact.netrow-8*oldf.s.bytes();
   auto [sp,newnet]=editsearch(oldf.s,re,net0);
   if(newnet>oldnet||oldnet<0){
    bool keep=newnet>0;Feature candidate;size_t oldbytes=fbytes(background_bytes,out.features);
    if(keep){auto x=re.score(activate(sp,d.raw),true);candidate={sp,move(x.rows)};applyfeature(d,e,sp,candidate.rows,1);}
    size_t afterbytes=keep?oldbytes-oldf.bytes()+candidate.bytes():(out.features.size()==1?background_bytes:oldbytes-oldf.bytes());
    double nowloss=rawloss(d,q,e,out.features.size());double before=out.loss;
    if(nowloss+8*afterbytes<before+8*oldbytes){
      if(keep){out.features[j]=move(candidate);j++;}else out.features.erase(out.features.begin()+j);
      out.loss=nowloss;
      cout<<"FEDIT kind="<<kind<<" j="<<j<<" n="<<out.features.size()<<" nll="<<out.loss<<" bytes="<<fbytes(background_bytes,out.features)<<" raw_delta="<<before-nowloss<<" time="<<sec()<<"\n"<<flush;
    }else{if(keep)applyfeature(d,e,candidate.s,candidate.rows,-1);applyfeature(d,e,oldf.s,oldf.rows,1);j++;}
   }else{applyfeature(d,e,oldf.s,oldf.rows,1);j++;}
   out.evals+=re.calls;out.activebyte+=re.activebyte;
  }
 }
 out.sec=sec();out.bytes=fbytes(background_bytes,out.features);
 cout<<"FFIT kind="<<kind<<" features="<<out.features.size()<<" nll="<<out.loss<<" bytes="<<out.bytes<<" sec="<<out.sec<<" proposals="<<out.proposals<<" hits="<<out.cachehits<<" evals="<<out.evals<<" activebyte="<<out.activebyte<<" maxcache_payload="<<out.maxcache<<" timed="<<(out.timed||sec()>=limit)<<"\n"<<flush;
 return out;
}
int main(int ac,char**av){
 initlogs();cout.precision(17);cerr.precision(12);if(ac!=4)return 1;string pre=av[2];double limit=stod(av[3]);Data d(readall(av[1]));auto st=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-st).count();};Base b(d);Model none;writecp(pre+"-base.bin",b,none,{b.nll,0,{}});auto base=readall(pre+"-base.bin");
 Forest tree(d,b);auto md=tree.fit(8);writetree(pre+"-tree-mdl.bin",base,md);auto bg=readall(pre+"-tree-mdl.bin");TicketTape q=base_tickets(d,b,md);
 cout<<"COMMON nll="<<md.nll<<" bytes="<<bg.size()<<" forest_nodes="<<tree.nodes.size()<<" full_sec="<<sec()<<"\n"<<flush;
 auto recur=fitfeatures(d,q,bg.size(),0,limit);writemodel(pre+"-recur.bin",bg,recur.features);assert(filesize(pre+"-recur.bin")==recur.bytes);
 auto stat=fitfeatures(d,q,bg.size(),1,limit);writemodel(pre+"-static.bin",bg,stat.features);assert(filesize(pre+"-static.bin")==stat.bytes);
 size_t cap=recur.bytes; // match total wire to recurrent, all train-only.
 auto tt=Clock::now();auto tsec=[&](){return chrono::duration<double>(Clock::now()-tt).count();};
 auto size=[&](const Tout&x){return base.size()+12+x.rowbytes;};
 double lo=0,hi=8;Tout best=md;int n=0;
 // Same existing tree at lambda8 fits automatically as subset of whole recurrent wire.
 if(size(best)>cap)throw runtime_error("base tree over fitted cap");
 while(tsec()<limit&&size(best)!=cap){
  double mid=(lo+hi)/2;if(mid<=lo||mid>=hi)break;
  auto x=tree.fit(mid);n++;
  if(size(x)<=cap){hi=mid;best=move(x);}else lo=mid;
  // stop if no unconstrained improvement can justify at least 1 additional full row; exact integer byte cap still honored.
  // Use exact observed dual gap, not a manually tuned quality threshold. Only floating arithmetic, no certified bound.
  double gap=hi*(cap-size(best));
  cout<<"CAPTRY n="<<n<<" lambda="<<mid<<" best_bytes="<<size(best)<<" best_nll="<<best.nll<<" gap="<<gap<<" time="<<tsec()<<"\n"<<flush;
  if(gap<1)break; // <1 bit total regret (integer ideal code-length resolution), report bound.
 }
 writetree(pre+"-tree-cap.bin",base,best);
 cout<<"TCAP bytes="<<size(best)<<" nll="<<best.nll<<" lambda_interval="<<lo<<","<<hi<<" dual_gap_upper="<<hi*(cap-size(best))<<" calls="<<n<<" sec="<<tsec()<<" total_sec="<<sec()<<"\n"<<flush;
}
