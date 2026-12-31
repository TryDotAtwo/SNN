// Exact unit-cost Levenshtein trie nearest, lexicographic input rank tie.
// All input tokens remapped to uint32 IDs; query unknown sentinel cannot match any key.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <cstring>
using U=uint32_t;using L=uint64_t;using S=int64_t;
static constexpr U NIL=0xffffffffu;
struct Node {U first=NIL,last=NIL,next=NIL,token=0,depth=0,lo=NIL,hi=0,minrank=NIL,term=NIL;};
struct Stats {L visited=0,generated=0,pruned=0,work=0,stack_peak=0;};
struct Trie {
 std::vector<Node> v;std::vector<U> tok;std::vector<L> off;U n,shortest=0;
 std::array<signed char,65536> mn{},sum{};
 Trie(const U* a,const L* o,U m):tok(a,a+o[m]),off(o,o+m+1),n(m){
  if(!m)throw std::runtime_error("empty");
  v.emplace_back();std::vector<U> path{0};L prev=0;
  for(U r=0;r<n;r++){
   L b=off[r],e=off[r+1],len=e-b;
   if(len>=NIL||e<b)throw std::runtime_error("length");
   L l=0;
   if(r){L p=off[r-1];while(l<prev&&l<len&&tok[p+l]==tok[b+l])l++;
    if((l==len&&l<=prev)||(l<prev&&l<len&&tok[p+l]>tok[b+l]))throw std::runtime_error("unsorted/duplicate");}
   path.resize(l+1);
   for(L j=l;j<len;j++){
    if(v.size()>=NIL)throw std::runtime_error("nodes");
    U p=path.back(),k=U(v.size());Node a0;a0.token=tok[b+j];a0.depth=U(j+1);v.push_back(a0);
    if(v[p].first==NIL)v[p].first=k;else v[v[p].last].next=k;
    v[p].last=k;path.push_back(k);
   }
   v[path.back()].term=r;prev=len;if(len<off[shortest+1]-off[shortest])shortest=r;
  }
  for(size_t i=v.size();i-->0;){
   Node& a0=v[i];if(a0.term!=NIL){a0.lo=a0.hi=a0.depth;a0.minrank=a0.term;}
   for(U k=a0.first;k!=NIL;k=v[k].next){a0.lo=std::min(a0.lo,v[k].lo);a0.hi=std::max(a0.hi,v[k].hi);a0.minrank=std::min(a0.minrank,v[k].minrank);}
  }
  for(U p=0;p<256;p++)for(U m0=0;m0<256;m0++){
   int s=0,b=0;for(int j=0;j<8;j++){s+=int((p>>j)&1)-int((m0>>j)&1);b=std::min(b,s);}
   mn[(p<<8)|m0]=b;sum[(p<<8)|m0]=s;
  }
 }
 U child(U i,U x)const{for(U j=v[i].first;j!=NIL;j=v[j].next){if(v[j].token==x)return j;if(v[j].token>x)break;}return NIL;}
 U initial(const U*q,L m)const{U i=0;for(L j=0;j<m;j++){U k=child(i,q[j]);if(k==NIL)break;i=k;}return v[i].minrank;}
 S lengthLB(U i,L m)const{auto&a=v[i];return std::max<S>(0,std::max<S>(S(a.lo)-S(m),S(m)-S(a.hi)));}
 bool bad(U i,S lb,S best,U rank)const{return lb>best||(lb==best&&v[i].minrank>=rank);}
 static L low(U k){return k==64?~L(0):(k?((L(1)<<k)-1):0);}
 struct BS {U i;L pv,mv;S s,lb;};
 static void update(L eq,L mask,L high,L &pv,L&mv,S&s){
  L xv=eq|mv,xh=(((eq&pv)+pv)^pv)|eq;
  L ph=mv|~(xh|pv),mh=pv&xh;
  if(ph&high)++s;if(mh&high)--s;
  ph=(ph<<1)|1;mh<<=1;pv=(mh|~(xv|ph))&mask;mv=(ph&xv)&mask;
 }
 S range_min(const BS&b,U a,U z)const{
  S x=S(v[b.i].depth)+__builtin_popcountll(b.pv&low(a))-__builtin_popcountll(b.mv&low(a)),r=x;
  L p=b.pv>> (a==64?63:a),m=b.mv>>(a==64?63:a);if(a==64)p=m=0;
  for(U j=a;j<z;){
   U k=std::min<U>(8,z-j);L mask=low(k);U id=U(((p&mask)<<8)|(m&mask));
   r=std::min(r,x+mn[id]);x+=sum[id];p>>=k;m>>=k;j+=k;
  }return r;
 }
 S bitlb(BS &b,U m)const{
  auto&a=v[b.i];S rmin=S(a.lo)-a.depth,rmax=S(a.hi)-a.depth;
  if(rmin>S(m))return S(a.depth)+rmin-S(m);
  U l=U(std::max<S>(0,S(m)-rmax)),h=U(std::min<S>(m,S(m)-rmin));
  return std::max(lengthLB(b.i,m),range_min(b,l,h));
 }
 U bits(const U*q,U m,S &best,Stats&z)const{
  U rank=initial(q,m);L mask=low(m),high=L(1)<<(m-1);
  std::unordered_map<U,L> pe;for(U j=0;j<m;j++)pe[q[j]]|=L(1)<<j;
  auto get=[&](U x){auto p=pe.find(x);return p==pe.end()?L(0):p->second;};
  L pv=mask,mv=0;best=m;
  for(L j=off[rank];j<off[rank+1];j++){update(get(tok[j]),mask,high,pv,mv,best);z.work++;}
  std::vector<BS> stk;BS root{0,mask,0,S(m),0};root.lb=bitlb(root,m);stk.push_back(root);
  while(!stk.empty()){
   z.stack_peak=std::max<L>(z.stack_peak,stk.size());BS b=stk.back();stk.pop_back();z.visited++;
   if(bad(b.i,b.lb,best,rank)){z.pruned++;continue;}
   auto&a=v[b.i];if(a.term!=NIL&&(b.s<best||(b.s==best&&a.term<rank))){best=b.s;rank=a.term;}
   size_t mark=stk.size();
   for(U j=a.first;j!=NIL;j=v[j].next){
    BS c{j,b.pv,b.mv,b.s,0};update(get(v[j].token),mask,high,c.pv,c.mv,c.s);z.work++;z.generated++;
    // cheap sound prefix minimum bound before exact length-restricted row bound
    S l=std::max(lengthLB(j,m),S(v[j].depth)-__builtin_popcountll(c.mv));
    if(bad(j,l,best,rank)){z.pruned++;continue;}
    c.lb=bitlb(c,m);if(bad(j,c.lb,best,rank)){z.pruned++;continue;}stk.push_back(c);
   }
   // lower bound / min rank first, search-order heuristic only
   std::sort(stk.begin()+mark,stk.end(),[&](const BS&a0,const BS&b0){return a0.lb!=b0.lb?a0.lb>b0.lb:v[a0.i].minrank>v[b0.i].minrank;});
  }return rank;
 }
 struct Band {U i;L lo;std::vector<S> r;S lb;};
 static S get(const Band&a,L j,S inf){return j<a.lo||j-a.lo>=a.r.size()?inf:std::min(inf,a.r[j-a.lo]);}
 S dplb(const Band&b,L m,S best)const{
  auto&a=v[b.i];S rmin=S(a.lo)-a.depth,rmax=S(a.hi)-a.depth;
  if(rmin>S(m))return S(a.depth)+rmin-S(m);
  L l=std::max<S>(0,S(m)-rmax),h=std::min<S>(m,S(m)-rmin);S q=best+1;
  l=std::max(l,b.lo);h=std::min(h,b.lo+b.r.size()-1);
  if(l<=h)for(L j=l;j<=h;j++)q=std::min(q,b.r[j-b.lo]);
  return std::max(lengthLB(b.i,m),q);
 }
 U dp(const U*q,L m,S&best,Stats&z)const{
  U rank=initial(q,m);L n0=off[rank+1]-off[rank],k=std::min(n0,m);
  // Constructive Hamming+length edit path upper, exact incumbent recovered via search.
  best=std::max(n0,m)-k;for(L j=0;j<k;j++)best+=(tok[off[rank]+j]!=q[j]);
  Band root{0,0,{},0};for(L j=0;j<=std::min<L>(m,best);j++)root.r.push_back(S(j));root.lb=dplb(root,m,best);
  std::vector<Band> stk;stk.push_back(std::move(root));
  while(!stk.empty()){
   z.stack_peak=std::max<L>(z.stack_peak,stk.size());Band b=std::move(stk.back());stk.pop_back();z.visited++;
   if(bad(b.i,b.lb,best,rank)){z.pruned++;continue;}
   auto&a=v[b.i];S s=get(b,m,best+1);
   if(a.term!=NIL&&(s<best||(s==best&&a.term<rank))){best=s;rank=a.term;}
   size_t mark=stk.size();
   for(U j=a.first;j!=NIL;j=v[j].next){
    if(bad(j,lengthLB(j,m),best,rank)){z.pruned++;continue;}
    S d=v[j].depth,inf=best+1;L l=std::max<S>(0,d-best),h=std::min<S>(m,d+best);
    if(l>h){z.pruned++;continue;}
    Band c{j,l,{},0};c.r.reserve(h-l+1);
    for(L x=l;x<=h;x++){
     S y;if(x==0)y=d;
     else y=std::min({get(b,x,inf)+1,c.r.empty()?inf:c.r.back()+1,get(b,x-1,inf)+S(q[x-1]!=v[j].token)});
     c.r.push_back(std::min(inf,y));z.work++;
    }
    z.generated++;c.lb=dplb(c,m,best);
    if(bad(j,c.lb,best,rank)){z.pruned++;continue;}stk.push_back(std::move(c));
   }
   std::sort(stk.begin()+mark,stk.end(),[&](const Band&a0,const Band&b0){return a0.lb!=b0.lb?a0.lb>b0.lb:v[a0.i].minrank>v[b0.i].minrank;});
  }return rank;
 }
 U query(const U*q,L m,S&best,Stats&z,int mode=0)const{
  if(!m){best=v[0].lo;return shortest;}
  if(m<=64&&mode!=1)return bits(q,U(m),best,z);
  return dp(q,m,best,z);
 }
};
extern "C" {
void* nn_build(const U*a,const L*o,U n){try{return new Trie(a,o,n);}catch(...){return nullptr;}}
void nn_free(void*p){delete static_cast<Trie*>(p);}
L nn_nodes(void*p){return static_cast<Trie*>(p)->v.size();}
L nn_payload(void*p){auto&t=*static_cast<Trie*>(p);return sizeof(Trie)+t.v.capacity()*sizeof(Node)+t.tok.capacity()*sizeof(U)+t.off.capacity()*sizeof(L);}
U nn_query(void*p,const U*q,L m,S*d,L*st,int mode){
 try{Stats z;S best=0;U r=static_cast<Trie*>(p)->query(q,m,best,z,mode);*d=best;
 st[0]=z.visited;st[1]=z.generated;st[2]=z.pruned;st[3]=z.work;st[4]=z.stack_peak;return r;}catch(...){return NIL;}
}
}
