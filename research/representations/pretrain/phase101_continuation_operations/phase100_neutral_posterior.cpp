// Full-source all-use posterior for proper frozen continuation lift.
#include "phase100_neutral_lift_native.cpp"
namespace neutral_lift {
struct Post{U words,states,lengths,docs,events,complete,strict,prob_terms,named;double seconds;};
struct Arc{U length;UI word;R weight;};
static Post posterior(Runner&r,const U*off,U docs,const uint8_t*bank,const Word*words,U nw,R*dur,R*boost,R*shadow,R*launch,R*probmat,U nc){
 if(!off||!docs||off[0]||off[docs]!=r.n||!dur||!shadow||!launch||(nw&&!boost))throw std::invalid_argument("posterior packet");
 U D=r.tickets.size()-1,S0=r.m.N.size();
 for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>r.n)throw std::invalid_argument("posterior offset");
 auto find=[&](UI q,unsigned c){auto i=std::lower_bound(r.T[q].child.begin(),r.T[q].child.end(),std::pair<unsigned,UI>{c,0});return i!=r.T[q].child.end()&&i->first==c?i->second:UINT32_MAX;};
 if(W(r.s.named)+W(r.T.size())*sizeof(UI)+W(nw+D+1)*sizeof(Arc)>r.mem)throw std::length_error("posterior trie/arc preflight");
 std::vector<UI> ids(r.T.size(),UINT32_MAX);for(U j=0;j<nw;j++){UI q=0;for(U i=0;i<words[j].length;i++)q=find(q,bank[words[j].offset+i]);ids[q]=j;boost[j]={};}
 std::fill(dur,dur+D+1,R{});std::fill(launch,launch+S0,R{});*shadow={};
 if(probmat&&W(nw)*S0!=nc)throw std::invalid_argument("posterior probability matrix");
 W named=W(r.s.named)+W(r.T.size())*sizeof(UI)+W(D+nw+S0+1)*sizeof(R)+W(nc)*sizeof(R);
 if(named>r.mem)throw std::length_error("posterior named cap");
 std::vector<U>lens;for(U l=1;l<=D;l++)if(r.tickets[l])lens.push_back(l);
 std::vector<R>f,g;std::vector<UI>state;std::vector<Arc>arcs;
 arcs.reserve(lens.size()+nw);Post out{};out.words=nw;out.states=S0;out.lengths=D;out.docs=docs;out.events=r.n;
 for(U d=0;d<docs;d++){
  r.check();U a=off[d],b=off[d+1],L=b-a;
  W extra=W(L+1)*(2*sizeof(R)+sizeof(UI))+W(arcs.capacity())*sizeof(Arc)+W(lens.capacity())*sizeof(U);
  if(named+extra>r.mem)throw std::length_error("posterior doc cap");out.named=std::max(out.named,U(named+extra));
  state.resize(L+1);state[0]=0;for(U i=0;i<L;i++)state[i+1]=r.next(state[i],r.raw[a+i]);
  auto get=[&](U i){
   arcs.clear();U rem=L-i;
   for(U l:lens)arcs.push_back({l,UINT32_MAX,ki(W(r.tickets[l])*r.v)});
   UI q=0;
   for(U j=0;j<std::min(D,rem);j++){q=find(q,r.raw[a+i+j]);if(q==UINT32_MAX)break;
    if(ids[q]!=UINT32_MAX)arcs.push_back({j+1,ids[q],ki(r.coeff(j+1,r.T[q].odds))});
   }
   if(q!=UINT32_MAX&&rem<D&&!r.T[q].child.empty()){
    r.work.clear();r.work.push_back({q,state[L],one(),false});
    U traversed=0;while(!r.work.empty()){
     if((++traversed&65535)==0)r.check();auto x=r.work.back();r.work.pop_back();auto &v=r.T[x.node];
     if(x.self&&ids[x.node]!=UINT32_MAX)arcs.push_back({v.depth,ids[x.node],km(x.p,r.coeff(v.depth,v.odds))});
     for(auto [ch,node]:v.child)r.work.push_back({node,r.next(x.state,ch),kt(x.p,r.prob(x.state,ch)),true});
    }
   }
  };
  f.assign(L+1,R{});g.assign(L+1,R{});W actual=W(state.capacity())*sizeof(UI)+W(f.capacity()+g.capacity())*sizeof(R)+W(arcs.capacity())*sizeof(Arc)+W(lens.capacity())*sizeof(U);if(named+actual>r.mem)throw std::length_error("posterior actual capacity");out.named=std::max(out.named,U(named+actual));f[L]=one();
  for(U i=L;i;){--i;if((i&1023)==0)r.check();get(i);R z{};for(auto &q:arcs)z=kp(z,kt(q.weight,q.length<=L-i?f[i+q.length]:one()));f[i]=divide(z,r.norm(state[i]));}
  g.assign(L+1,R{});g[0]=one();
  for(U i=0;i<L;i++){
   if((i&1023)==0)r.check();if(!g[i].lo.m)continue;
   R Z=r.norm(state[i]),base=divide(g[i],Z),coef=divide(base,f[0]);
   launch[state[i]]=kp(launch[state[i]],divide(kt(g[i],f[i]),f[0]));
   get(i);for(auto &q:arcs){
    bool complete=q.length<=L-i;R w=kt(coef,q.weight),post=complete?kt(w,f[i+q.length]):w;
    dur[q.length]=kp(dur[q.length],post);
    if(q.word==UINT32_MAX)*shadow=kp(*shadow,post);else boost[q.word]=kp(boost[q.word],post);
    if(complete){g[i+q.length]=kp(g[i+q.length],kt(base,q.weight));++out.complete;}else ++out.strict;
   }
  }
 }
 if(probmat)for(UI s=0;s<S0;s++){r.check();for(U w=0;w<nw;w++){
  auto &q=probmat[U(s)*nw+w];q={};if(!launch[s].lo.m)continue;
  UI state0=s;R pr=one();for(U j=0;j<words[w].length;j++){unsigned c=bank[words[w].offset+j];pr=kt(pr,r.prob(state0,c));state0=r.next(state0,c);++out.prob_terms;}
  q=pr;
 }}
 out.seconds=elapsed(r.start);return out;
}
extern "C" int lift_posterior(void*model,const void*raw,U n,const U*offsets,U docs,const U*lengths,U depth,U denominator,const uint8_t*bank,U nb,const Word*words,U nw,U memory,double seconds,R*dur,R*boost,R*shadow,R*launch,R*probmat,U nc,Post*out)noexcept{
 try{if(!model||!out)throw std::invalid_argument("model");Runner r(*static_cast<Model*>(model),static_cast<const uint8_t*>(raw),n,lengths,depth,denominator,bank,nb,words,nw,memory,seconds);*out=posterior(r,offsets,docs,bank,words,nw,dur,boost,shadow,launch,probmat,nc);return 0;}catch(const std::exception&e){fprintf(stderr,"posterior: %s\n",e.what());return 2;}catch(...){return 3;}
}
extern "C" int lift_posterior_effective(void*model,const void*raw,U n,const U*offsets,U docs,const U*lengths,U depth,U denominator,const uint8_t*bank,U nb,const Word*words,U nw,U memory,double seconds,R*dur,R*boost,R*shadow,R*launch,R*probmat,U nc,Post*out)noexcept{
 try{if(!model||!out)throw std::invalid_argument("model");Runner r(*static_cast<Model*>(model),static_cast<const uint8_t*>(raw),n,lengths,depth,denominator,bank,nb,words,nw,memory,seconds,true);*out=posterior(r,offsets,docs,bank,words,nw,dur,boost,shadow,launch,probmat,nc);return 0;}catch(const std::exception&e){fprintf(stderr,"posterior: %s\n",e.what());return 2;}catch(...){return 3;}
}

}
