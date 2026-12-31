// Exact directed finite-source score for a proper neutral continuation lift.
// No training or corpus acquisition here. FNG model remains frozen.
#include "frozen_context_native.cpp"
#include <utility>
namespace neutral_lift {
using frozen_context::Model; using frozen_context::SessionStats;
static S quotient(S a,S b,bool up){
 if(!b.m)throw std::invalid_argument("positive interval divisor");
 if(!a.m)return {};
 W z=W(a.m)<<64,q=z/b.m;
 if(up&&z%b.m)++q;
 return ks(norm(q,a.e-b.e-64,up));
}
static R divide(R a,R b){return kr({quotient(a.lo,b.hi,false),quotient(a.hi,b.lo,true)});}
struct Word{U offset,length,odds;};
struct Trie{std::vector<std::pair<unsigned,UI>> child;U odds=0;UI depth=0;};
struct Frame{UI node,state;R p;bool self;};
struct Stats{R relative,paid;U docs,events,normalizers,edges,complete,strict,maxdepth,named;double seconds;};
struct Runner{
 Model &m;const uint8_t*raw;U n;
 std::vector<Trie>T;std::vector<U>tickets;U v;bool effective;W total=0;std::vector<W>tail;
 std::vector<R>Z;std::vector<R>P;std::vector<UI>trans;
 std::vector<Frame> work;
 SessionStats ss{};Stats s{};Clock::time_point start;double budget;U mem;
 Runner(Model&base,const uint8_t*x,U N,const U*len,U depth,U den,const uint8_t*bank,U nb,const Word*words,U nw,U memory,double sec,bool eff=false):m(base),raw(x),n(N),v(den),effective(eff),start(Clock::now()),budget(sec),mem(memory){
  if(!depth||depth>=UINT32_MAX||!den||!len||(!raw&&n)||(!bank&&nb)||(!words&&nw))throw std::invalid_argument("lift ABI");
  if((W(nb)+1)*(sizeof(Trie)+sizeof(Frame)+4*sizeof(std::pair<unsigned,UI>))+W(depth+1)*(sizeof(U)+sizeof(W))>mem)throw std::length_error("lift trie input cap");
  T.reserve(nb+1);tickets.assign(len,len+depth+1);if(tickets[0])throw std::invalid_argument("zero length ticket");
  tail.resize(depth+1);for(U i=depth;i;i--){total+=tickets[i];tail[i-1]=tail[i]+tickets[i];}
  if(!total||total>UINT64_MAX||total*v>~W(0))throw std::invalid_argument("letter total");
  T.emplace_back();for(U j=0;j<nw;j++){auto w=words[j];if(!w.length||w.length>depth||(!effective&&!tickets[w.length])||!w.odds||w.offset>nb||w.length>nb-w.offset)throw std::invalid_argument("operation");
   UI q=0;for(U i=0;i<w.length;i++){unsigned c=bank[w.offset+i];auto it=std::find_if(T[q].child.begin(),T[q].child.end(),[&](auto x){return x.first==c;});if(it!=T[q].child.end())q=it->second;else{UI k=T.size();if(k==UINT32_MAX)throw std::length_error("trie");UI d=T[q].depth+1;T[q].child.emplace_back(c,k);T.emplace_back();T.back().depth=d;q=k;}}
   if(T[q].odds)throw std::invalid_argument("duplicate operation");T[q].odds=w.odds;
  }
  W trie=W(T.capacity())*sizeof(Trie)+W(T.size())*sizeof(Frame);
  for(auto &tn:T){std::sort(tn.child.begin(),tn.child.end());trie+=W(tn.child.capacity())*sizeof(std::pair<unsigned,UI>);}
  if((W(m.N.size())+W(m.F.size())*256)*sizeof(R)+W(m.N.size())*256*sizeof(UI)+trie+W(depth+1)*(sizeof(U)+sizeof(W))>mem)throw std::length_error("lift resource");
  work.reserve(T.size());
  Z.resize(m.N.size());P.resize(m.F.size()*256);trans.resize(m.N.size()*256,UINT32_MAX);s.maxdepth=depth;
  s.named=Z.capacity()*sizeof(R)+P.capacity()*sizeof(R)+trans.capacity()*sizeof(UI)+U(trie)+tail.capacity()*sizeof(W)+tickets.capacity()*sizeof(U);
 }
 W coeff(U l,U u){return W(effective?total:W(tickets[l]))*u;}
 void check(){frozen_context::timecheck(start,budget);}
 UI next(UI state,unsigned c){UI &k=trans[U(state)*256+c];if(k==UINT32_MAX)k=m.step(state,c,ss);return k;}
 R prob(UI state,unsigned c){R &p=P[U(m.N[state].emit)*256+c];if(!p.lo.m)p=m.probability(m.N[state].emit,c,ss);return p;}
 R hypothetical(UI q,UI state,R pr,bool self){
  R z{};work.clear();work.push_back({q,state,pr,self});
  while(!work.empty()){
   auto f=work.back();work.pop_back();auto &node=T[f.node];
   if(f.self&&node.odds)z=kp(z,km(f.p,coeff(node.depth,node.odds)));
   for(auto [c,child]:node.child){if((++s.edges&65535)==0)check();work.push_back({child,next(f.state,c),kt(f.p,prob(f.state,c)),true});}
  }
  return z;
 }
 R norm(UI state){R &z=Z[state];if(!z.lo.m){check();z=kp(ki(total*v),hypothetical(0,state,one(),false));++s.normalizers;}return z;}
 Stats run(const U*offsets,U docs,I fee){
  if(!offsets||!docs||offsets[0]||offsets[docs]!=n)throw std::invalid_argument("docs");
  for(U d=0;d<docs;d++)if(offsets[d]>offsets[d+1]||offsets[d+1]>n)throw std::invalid_argument("offset ordering");
  R product=one();U D=tickets.size()-1;
  std::vector<U> lengths;for(U l=1;l<=D;l++)if(tickets[l])lengths.push_back(l);
  std::vector<R>f;std::vector<UI>states;
  for(U d=0;d<docs;d++){check();U a=offsets[d],b=offsets[d+1];if(a>b)throw std::invalid_argument("offset ordering");U L=b-a;
   if(W(s.named)+W(L+1)*(sizeof(R)+sizeof(UI))>mem)throw std::length_error("lift DP cap");
   states.resize(L+1);states[0]=0;for(U i=0;i<L;i++)states[i+1]=next(states[i],raw[a+i]);
   f.assign(L+1,R{});f[L]=one();
   for(U i=L;i;){--i;if((i&1023)==0)check();U remain=L-i;R z=ki(tail[std::min(remain,D)]*v);
    for(U l:lengths){if(l>remain)break;z=kp(z,km(f[i+l],W(tickets[l])*v));++s.complete;}
    UI q=0;for(U j=0;j<std::min(D,remain);j++){unsigned c=raw[a+i+j];auto it=std::lower_bound(T[q].child.begin(),T[q].child.end(),std::pair<unsigned,UI>{c,0});if(it==T[q].child.end()||it->first!=c){q=UINT32_MAX;break;}q=it->second;auto &node=T[q];if(node.odds)z=kp(z,km(f[i+j+1],coeff(j+1,node.odds)));}
    if(q!=UINT32_MAX&&remain<D&&!T[q].child.empty()){z=kp(z,hypothetical(q,states[L],one(),false));++s.strict;}
    f[i]=divide(z,norm(states[i]));
   }
   product=kt(product,f[0]);s.events+=L;++s.docs;
  }
  s.relative=product;s.paid=product;
  for(S*p:{&s.paid.lo,&s.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("fee exponent");p->e=I(e);}
  s.named+=f.capacity()*sizeof(R)+states.capacity()*sizeof(UI)+lengths.capacity()*sizeof(U);s.seconds=elapsed(start);return s;
 }
};
extern "C" int lift_score(void*model,const void*raw,U n,const U*offsets,U docs,const U*lengths,U depth,U denominator,const uint8_t*bank,U nb,const Word*words,U nw,I fee,U memory,double seconds,Stats*out)noexcept{
 try{if(!model||!out)throw std::invalid_argument("model");Runner r(*static_cast<Model*>(model),static_cast<const uint8_t*>(raw),n,lengths,depth,denominator,bank,nb,words,nw,memory,seconds);*out=r.run(offsets,docs,fee);return 0;}catch(const std::exception&e){fprintf(stderr,"lift: %s\n",e.what());return 2;}catch(...){return 3;}
}
extern "C" int lift_score_effective(void*model,const void*raw,U n,const U*offsets,U docs,const U*lengths,U depth,U denominator,const uint8_t*bank,U nb,const Word*words,U nw,I fee,U memory,double seconds,Stats*out)noexcept{
 try{if(!model||!out)throw std::invalid_argument("model");Runner r(*static_cast<Model*>(model),static_cast<const uint8_t*>(raw),n,lengths,depth,denominator,bank,nb,words,nw,memory,seconds,true);*out=r.run(offsets,docs,fee);return 0;}catch(const std::exception&e){fprintf(stderr,"lift: %s\n",e.what());return 2;}catch(...){return 3;}
}

}
