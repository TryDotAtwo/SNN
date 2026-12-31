// Complete neutral joint duration/operation birth derivative.
// No duration law guessed: all start opportunities use the exact r1=1 boundary.
#include "phase100_neutral_lift_native.cpp"
namespace neutral_lift {
struct Exposure{U words,events,docs,complete,strict,flow_edges,flow_terms,max_frontier,named;double seconds;};
using Mass=std::pair<UI,R>;
struct Flow{UI node;U nextchild;std::vector<Mass>mass;};
static Exposure exposure(Runner&r,const U*off,U docs,const uint8_t*bank,const Word*words,U nw,R*expected,R*observed){
 if(!off||!docs||off[0]||off[docs]!=r.n||(!expected&&nw)||(!observed&&nw))throw std::invalid_argument("exposure packet");
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>r.n)throw std::invalid_argument("exposure offset");
 auto find=[&](UI q,unsigned c){auto it=std::lower_bound(r.T[q].child.begin(),r.T[q].child.end(),std::pair<unsigned,UI>{c,0});return it!=r.T[q].child.end()&&it->first==c?it->second:UINT32_MAX;};
 std::vector<UI> ids(r.T.size(),UINT32_MAX);for(U i=0;i<nw;i++){UI q=0;for(U j=0;j<words[i].length;j++){q=find(q,bank[words[i].offset+j]);if(q==UINT32_MAX)throw std::logic_error("offered trie");}ids[q]=i;expected[i]={};observed[i]={};}
 U S0=r.m.N.size(),D=r.tickets.size()-1;W bound=W(r.s.named)+W(S0)*(sizeof(U)+sizeof(R)+sizeof(UI)+W(D+1)*sizeof(Mass))+W(nw)*sizeof(U)+W(r.T.size())*sizeof(UI)+W(D+1)*(sizeof(Flow)+sizeof(Frame));
 if(bound>r.mem)throw std::length_error("exposure named cap");
 std::vector<U> counts(S0),hits(nw);Exposure z{};z.words=nw;z.docs=docs;z.events=r.n;z.named=U(bound);
 // Actual all-source state exposure and complete matches; strict censored
 // suffix contributions integrate every compatible hypothetical continuation.
 for(U d=0;d<docs;d++){
  r.check();U a=off[d],b=off[d+1];UI state=0;
  for(U i=a;i<b;i++){if((i&4095)==0)r.check();++counts[state];state=r.next(state,r.raw[i]);UI q=0;
   for(U j=i;j<b&&j-i<D;j++){q=find(q,r.raw[j]);if(q==UINT32_MAX)break;if(ids[q]!=UINT32_MAX){++hits[ids[q]];++z.complete;}}
  }
  U at=b-a>D-1?b-D+1:a;
  for(U i=at;i<b;i++){UI q=0;for(U j=i;j<b;j++){q=find(q,r.raw[j]);if(q==UINT32_MAX)break;}
   if(q==UINT32_MAX||r.T[q].child.empty())continue;
   r.work.clear();r.work.push_back({q,state,one(),false});
   while(!r.work.empty()){auto f=r.work.back();r.work.pop_back();if(f.self&&ids[f.node]!=UINT32_MAX){auto id=ids[f.node];observed[id]=kp(observed[id],f.p);++z.strict;}
    for(auto [c,child]:r.T[f.node].child)r.work.push_back({child,r.next(f.state,c),kt(f.p,r.prob(f.state,c)),true});
   }
  }
 }
 for(U i=0;i<nw;i++)observed[i]=kp(observed[i],ki(hits[i]));
 // Shared trie propagation. Deterministic identical next states are merged
 // exactly at every prefix, so histories forgotten by the automaton do not
 // create a state×word product table.
 std::vector<Flow> stack;stack.reserve(D+1);stack.push_back({0,0,{}});auto &root=stack.back().mass;root.reserve(S0);
 for(UI s=0;s<S0;s++)if(counts[s])root.emplace_back(s,ki(counts[s]));
 std::vector<R> acc(S0);std::vector<UI> touched;touched.reserve(S0);
 while(!stack.empty()){
  auto &f=stack.back();auto &node=r.T[f.node];
  if(f.nextchild==0&&ids[f.node]!=UINT32_MAX){R v{};for(auto &m:f.mass)v=kp(v,m.second);expected[ids[f.node]]=v;}
  z.max_frontier=std::max<U>(z.max_frontier,f.mass.size());
  if(f.nextchild==node.child.size()){stack.pop_back();continue;}
  r.check();auto [c,child]=node.child[f.nextchild++];touched.clear();
  for(auto &[st,mass]:f.mass){UI next=r.next(st,c);R x=kt(mass,r.prob(st,c));if(!acc[next].lo.m)touched.push_back(next);acc[next]=kp(acc[next],x);++z.flow_terms;}
  std::vector<Mass> x;x.reserve(touched.size());for(UI j:touched){x.emplace_back(j,acc[j]);acc[j]={};}
  ++z.flow_edges;stack.push_back({child,0,std::move(x)});
 }
 z.seconds=elapsed(r.start);return z;
}
extern "C" int lift_exposure(void*model,const void*raw,U n,const U*offsets,U docs,const U*lengths,U depth,const uint8_t*bank,U nb,const Word*words,U nw,U memory,double seconds,R*expected,R*observed,Exposure*out)noexcept{
 try{Runner r(*static_cast<Model*>(model),static_cast<const uint8_t*>(raw),n,lengths,depth,1,bank,nb,words,nw,memory,seconds);*out=exposure(r,offsets,docs,bank,words,nw,expected,observed);return 0;}catch(const std::exception&e){fprintf(stderr,"exposure: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
