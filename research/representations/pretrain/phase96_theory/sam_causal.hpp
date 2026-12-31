#pragma once
// Compact online suffix automaton + deterministic Euler AVL.
// Source only. Exact COPY snapshot + length-indexed original PPM cap.
// Caller supplies actual causal bytes and consumes exact integer moments;
// no raw training fixture or approximate probability kernel.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <type_traits>
namespace kat_sam {
using UI=uint32_t; using U=uint64_t; using W=__uint128_t;
static constexpr UI NIL=std::numeric_limits<UI>::max();
inline U ck(W x){if(x>std::numeric_limits<U>::max())throw std::overflow_error("SAM count");return U(x);}
struct CF {U count=0,total=0;};
struct Tok{UI l=0,r=0,p=0,size=1,count=0;uint8_t h=1,own=0;};
struct Edge{UI dst=0,next=0;uint8_t byte=0;};
struct Run{UI lo=0,hi=0,v=0;};
struct Rec{UI end=0,v=0,rank=0;};
struct Bound{UI lo=0,hi=0,count=0;};
static_assert(sizeof(Tok)==24 && sizeof(Edge)==12 && sizeof(Run)==12 && sizeof(Rec)==12,
              "native named layout ABI");
template<class Flag>
struct State{
 UI len=0,link=NIL,end=0,go=0,left=0,sibling=0,entry=0,exit=0;
 Flag ctx=0,out=0;
};
static_assert(sizeof(State<uint8_t>)==36,"native flag layout ABI");

class AVL{
 public:
 std::vector<Tok>N;UI root=0;
 U ins_visits=0,rank_visits=0,prefix_visits=0,rotations=0;
 AVL(){Tok z;z.size=z.h=0;N.push_back(z);}
 UI size(UI x)const{return N[x].size;}
 uint8_t height(UI x)const{return N[x].h;}
 void pull(UI x){
  auto&n=N[x];auto&a=N[n.l];auto&b=N[n.r];
  n.size=1+a.size+b.size;n.count=n.own+a.count+b.count;
  n.h=uint8_t(1+std::max(a.h,b.h));
 }
 UI rr(UI x){
  ++rotations;auto&X=N[x];UI y=X.l;auto&Y=N[y];UI b=Y.r,p=X.p;
  Y.r=x;Y.p=p;X.p=y;X.l=b;if(b)N[b].p=x;pull(x);pull(y);return y;
 }
 UI rl(UI x){
  ++rotations;auto&X=N[x];UI y=X.r;auto&Y=N[y];UI b=Y.l,p=X.p;
  Y.l=x;Y.p=p;X.p=y;X.r=b;if(b)N[b].p=x;pull(x);pull(y);return y;
 }
 UI bal(UI x){
  pull(x);auto&X=N[x];UI a=X.l,b=X.r;
  if(height(a)>height(b)+1){
   if(height(N[a].r)>height(N[a].l)){X.l=rl(a);N[X.l].p=x;}return rr(x);
  }
  if(height(b)>height(a)+1){
   if(height(N[b].l)>height(N[b].r)){X.r=rr(b);N[X.r].p=x;}return rl(x);
  }return x;
 }
 UI ins(UI x,UI y,UI k,UI p){
  ++ins_visits;if(!x){N[y].p=p;return y;}auto&X=N[x];UI n=size(X.l);
  if(k<=n)X.l=ins(X.l,y,k,x);else X.r=ins(X.r,y,k-n-1,x);
  UI z=bal(x);N[z].p=p;return z;
 }
 UI insert(UI k,bool owner){
  if(k>size(root)||N.size()>=N.capacity()||N.size()>=NIL)throw std::length_error("SAM Euler admission");
  UI y=UI(N.size());Tok z;z.count=z.own=owner;N.push_back(z);root=ins(root,y,k,0);return y;
 }
 UI rank(UI x){
  if(!x||x>=N.size())throw std::invalid_argument("SAM token");
  UI z=size(N[x].l);
  while(N[x].p){++rank_visits;UI p=N[x].p;if(N[p].r==x)z+=1+size(N[p].l);else if(N[p].l!=x)throw std::logic_error("AVL parent");x=p;}
  if(x!=root)throw std::logic_error("AVL root");return z;
 }
 UI prefix(UI k){
  if(k>size(root))throw std::invalid_argument("SAM prefix");
  UI z=0,x=root;
  while(x&&k){++prefix_visits;auto&X=N[x];UI a=size(X.l);
   if(k<=a)x=X.l;else{z+=N[X.l].count+X.own;k-=a+1;x=X.r;}}
  return z;
 }
 Bound bound(UI a,UI b){
  UI l=rank(a),r=rank(b);if(l>r)throw std::logic_error("Euler brackets");
  return {l,r,prefix(r+1)-prefix(l)};
 }
};
template<class Flag=uint8_t>
class Index{
 static_assert(std::is_unsigned<Flag>::value,"unsigned flag");
 public:
 U H,K;UI L,D,limit,used=2;U dropped=0;bool failed=false;
 std::vector<State<Flag>>S;std::vector<Edge>E;AVL euler;
 std::vector<Run>runs,next;
 std::vector<Rec>recent;UI first=0,nrecent=0;U ranked=~U(0);
 std::vector<uint8_t>raw;std::vector<UI>planned;
 UI last=0;
 U clones=0,transition_steps=0,redirect_steps=0,run_visits=0,recent_visits=0,snapshots=0,edge_checks=0;
 static U needed(U H,U K,U L,U D){
  return ck(W(2*W(H)+1)*sizeof(State<Flag>)+W(3*W(H)+1)*sizeof(Edge)
      +W(4*W(H)+3)*sizeof(Tok)+W(2)*std::min(H,L)*sizeof(Run)
      +W(std::min(H,K))*sizeof(Rec)+H+W(std::min(H,D==~U(0)?D:D+1))*sizeof(UI));
 }
 Index(U horizon,U maxcopy,U physical,U depth,U logical_limit,U mem):
 H(horizon),K(maxcopy),L(0),D(0),limit(0){
  if(!H||H>(NIL-4)/4||!K||physical<std::min(H,K)||physical<std::min(H,depth==~U(0)?depth:depth+1)
     ||logical_limit<=2||logical_limit>NIL)throw std::invalid_argument("SAM horizon/cap ABI");
  L=UI(std::min(H,physical));D=UI(std::min(H,depth));limit=UI(logical_limit);
  if(U(D)+1>=std::numeric_limits<Flag>::digits)throw std::length_error("PPM flag width");
  if(needed(H,K,L,D)>mem)throw std::length_error("SAM named reserve");
  S.reserve(size_t(2*H+1));E.reserve(size_t(3*H+1));euler.N.reserve(size_t(4*H+3));
  raw.reserve(size_t(H));runs.reserve(L);next.reserve(L);recent.resize(size_t(std::min(H,K)));planned.reserve(size_t(std::min(H,U(D)+1)));
  if(payload()>mem)throw std::length_error("SAM actual named capacity");
  E.push_back(Edge{});S.push_back(State<Flag>{});
  S[0].entry=euler.insert(0,false);S[0].exit=euler.insert(1,false);S[0].ctx=1;
 }
 U payload()const{
  return ck(W(S.capacity())*sizeof(State<Flag>)+W(E.capacity())*sizeof(Edge)+W(euler.N.capacity())*sizeof(Tok)
    +W(runs.capacity()+next.capacity())*sizeof(Run)+W(recent.capacity())*sizeof(Rec)+raw.capacity()+W(planned.capacity())*sizeof(UI));
 }
 static Flag bit(UI l){
  if(l>=std::numeric_limits<Flag>::digits)throw std::logic_error("PPM flag index");return Flag(Flag(1)<<l);
 }
 static Flag below(UI l){
  if(U(l)+1>=std::numeric_limits<Flag>::digits)return std::numeric_limits<Flag>::max();
  return Flag(bit(l+1)-1);
 }
 UI edge(UI v,unsigned c){
  for(UI e=S[v].go;e;e=E[e].next){++edge_checks;if(E[e].byte==c)return e;}return 0;
 }
 UI go(UI v,unsigned c){UI e=edge(v,c);return e?E[e].dst:0;}
 void add_edge(UI v,unsigned c,UI d){
  if(E.size()>=E.capacity()||E.size()>=NIL)throw std::length_error("SAM edge admission");
  UI e=UI(E.size());E.push_back({d,S[v].go,uint8_t(c)});S[v].go=e;
 }
 UI state(UI len,UI link,UI end){
  if(S.size()>=S.capacity()||S.size()>=NIL)throw std::length_error("SAM state admission");
  UI v=UI(S.size());State<Flag>q;q.len=len;q.link=link;q.end=end;S.push_back(q);return v;
 }
 unsigned left_byte(UI v,UI p)const{
  if(S[v].end<=S[p].len)throw std::logic_error("left context length");
  return raw[S[v].end-S[p].len-1];
 }
 void child(UI p,UI v){S[v].sibling=S[p].left;S[p].left=v;S[v].link=p;}
 void wrap(UI q,UI v,UI p){
  UI* a=&S[p].left;while(*a&&*a!=q)a=&S[*a].sibling;
  if(*a!=q)throw std::logic_error("suffix-link child");
  *a=v;S[v].sibling=S[q].sibling;S[v].link=p;child(v,q);
  S[v].entry=euler.insert(euler.rank(S[q].entry),false);
  S[v].exit=euler.insert(euler.rank(S[q].exit)+1,false);
 }
 void leaf(UI v,UI p){
  child(p,v);S[v].entry=euler.insert(euler.rank(S[p].exit),true);
  S[v].exit=euler.insert(euler.rank(S[p].exit),false);
 }
 void add_run(UI lo,UI hi,UI v){
  if(lo>hi)return;if(!v)throw std::logic_error("missing suffix transition");
  if(!next.empty()&&next.back().v==v&&next.back().hi+1==lo)next.back().hi=hi;
  else{if(next.size()>=next.capacity())throw std::length_error("suffix run");next.push_back({lo,hi,v});}
 }
 UI suffix(UI l){
  if(!l)return 0;if(l>raw.size())throw std::invalid_argument("suffix length");
  if(l>L){UI v=0;for(U i=raw.size()-l;i<raw.size();i++){v=go(v,raw[i]);if(!v)throw std::logic_error("suffix find");}return v;}
  auto i=std::lower_bound(runs.begin(),runs.end(),l,[](const Run&a,UI x){return a.hi<x;});
  if(i==runs.end()||i->lo>l)throw std::logic_error("suffix run coverage");return i->v;
 }
 void advance(unsigned c){
  UI en=UI(raw.size());UI cur=state(en,0,en),p=last,link=0,old=NIL,clone=0,len=0;
  while(p!=NIL&&!go(p,c)){++transition_steps;add_edge(p,c,cur);p=S[p].link;}
  if(p!=NIL){
   UI q=go(p,c);
   if(S[p].len+1==S[q].len)link=q;
   else{
    len=S[p].len+1;UI par=S[q].link;clone=state(len,par,S[q].end);old=q;link=clone;
    for(UI e=S[q].go;e;e=E[e].next)add_edge(clone,E[e].byte,E[e].dst);
    Flag m=below(len);S[clone].ctx=S[q].ctx&m;S[clone].out=S[q].out&m;
    S[q].ctx&=Flag(~m);S[q].out&=Flag(~m);wrap(q,clone,par);
    while(p!=NIL){UI e=edge(p,c);if(!e||E[e].dst!=q)break;++redirect_steps;E[e].dst=clone;p=S[p].link;}
    ++clones;
   }
  }
  leaf(cur,link);last=cur;ranked=~U(0);
  UI cap=UI(recent.size());UI j=(first+nrecent)%cap;
  if(nrecent==cap){j=first;first=(first+1)%cap;}else ++nrecent;
  recent[j]={en,cur,0};
  next.clear();add_run(1,1,go(0,c));
  for(auto z:runs){UI lo=z.lo,hi=std::min(z.hi,L-1);if(lo>hi)break;++run_visits;
   if(z.v==old&&lo<=len){UI k=std::min(hi,len);add_run(lo+1,k+1,go(clone,c));lo=k+1;}
   if(lo<=hi)add_run(lo+1,hi+1,go(z.v,c));
  }
  runs.swap(next);next.clear();
  if(runs.empty()||runs.back().hi!=std::min<U>(L,raw.size()))throw std::logic_error("suffix run");
 }
 void append(unsigned c){
  if(failed||c>=256||raw.size()>=H)throw std::length_error("SAM session/horizon");
  try{
   // Original logical PPM first-occurrence cap, LENGTH-specific flags.
   planned.clear();UI t=UI(raw.size());
   for(UI j=0;j<=std::min(D,t);j++){
    UI v=suffix(j);Flag x=bit(j),y=bit(j+1);
    if(!(S[v].ctx&x)){
     if(U(used)+2>limit){++dropped;break;}S[v].ctx|=x;used+=2;
    }
    UI u=go(v,c);
    if(!u||!(S[u].out&y)){
     if(used<limit){if(u)throw std::logic_error("PPM first outcome");++used;planned.push_back(j+1);}
     else ++dropped;
    }
   }
   raw.push_back(uint8_t(c));advance(c);
   for(UI l:planned)S[suffix(l)].out|=bit(l);
  }catch(...){failed=true;throw;}
 }
 Bound bound(UI v){
  if(failed||v>=S.size())throw std::invalid_argument("SAM state");
  return euler.bound(S[v].entry,S[v].exit);
 }
 void rank_recent(){
  if(ranked==raw.size())return;
  for(UI i=0;i<nrecent;i++){auto&r=recent[(first+i)%recent.size()];r.rank=euler.rank(S[r.v].entry);}
  ranked=raw.size();
 }
 CF snapshot(UI v,U m,U r){
  if(failed)throw std::runtime_error("failed SAM");
  if(!v)return {};
  U t=raw.size();if(!r||r>K||m>t)throw std::invalid_argument("SAM snapshot");
  U far=m>=K-r?m-(K-r):0,cut=t>=K?t-K:0;if(far<cut)throw std::length_error("SAM old cutoff");
  auto b=bound(v);rank_recent();U nr=0,n=0,k=K-r+1;W total=0;
  for(UI i=0;i<nrecent;i++){++recent_visits;auto e=recent[(first+i)%recent.size()];
   if(b.lo<=e.rank&&e.rank<=b.hi){++nr;if(e.end<=m){++n;total+=std::min<U>(k,m+1-e.end);}}}
  if(nr>b.count)throw std::logic_error("SAM terminal count");U old=b.count-nr;
  ++snapshots;return {old+n,ck(W(old)*k+total)};
 }
 template<class Fn>void preceding(UI v,UI r,Fn f){
  if(!v)return;
  if(!(S[S[v].link].len<r&&r<=S[v].len))throw std::invalid_argument("SAM left length");
  if(r<S[v].len){f(unsigned(raw[S[v].end-r-1]),v);return;}
  for(UI u=S[v].left;u;u=S[u].sibling)f(left_byte(u,v),u);
 }
 template<class Fn>void outgoing(UI age,Fn f){
  if(age>=K||age>raw.size())return;
  UI v=suffix(age);for(UI e=S[v].go;e;e=E[e].next)f(unsigned(E[e].byte),E[e].dst);
 }
 CF base(UI age,unsigned c){
  if(age>=K||age>raw.size())return {};return snapshot(go(suffix(age),c),raw.size()-age,U(age)+1);
 }
 template<class Fn>void context1(UI age,unsigned c,Fn f){
  if(age>=K||age>=raw.size())return;UI q=go(suffix(age),c);U m=raw.size()-age;UI r=age+1;
  preceding(q,r,[&](unsigned a,UI v){f(a,snapshot(v,m,r));});
 }
 template<class Fn>void denom1(Fn f){
  if(raw.empty())return;for(UI e=S[0].go;e;e=E[e].next)
   f(unsigned(E[e].byte),snapshot(E[e].dst,raw.size()-1,1).total);
 }
 CF context_raw(UI age,U d,unsigned c){
  U t=raw.size();if(!d||age>=K||age>t||d>t-age)return {};
  return snapshot(go(suffix(UI(U(age)+d)),c),t-age,U(age)+1);
 }
 U denom_raw(U d){
  U t=raw.size();if(!d||d>t)return 0;return snapshot(suffix(UI(d)),t-1,1).total;
 }
 template<class Fn>void ppm_contexts(Fn f){
  UI t=UI(raw.size());for(UI j=0;j<=std::min(D,t);j++){UI v=suffix(j);if(!(S[v].ctx&bit(j)))break;f(j,v);}
 }
 template<class Fn>void ppm_items(UI j,UI v,Fn f){
  for(UI e=S[v].go;e;e=E[e].next)if(S[E[e].dst].out&bit(j+1)){
   U n=bound(E[e].dst).count;if(!n)throw std::logic_error("PPM outcome");f(unsigned(E[e].byte),n);
  }
 }
};
} // namespace kat_sam
