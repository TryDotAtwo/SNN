// Exact source moments for actual ROP-provider confidence readout.
// Data-derived global ordered cut proposals, then exact per-leaf cells.
// No old model replay, no fixed bins, no target-conditioned provider.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
using U=unsigned __int128;
struct Box{int64_t lo,hi;};
struct Cell{uint64_t n=0;int64_t dl=0,dh=0,vl=0,vh=0;};
struct Rec{uint64_t lo,hi;uint32_t h;Cell c;};
struct Split{uint64_t lo,hi;double gain;uint64_t left,right;};
struct Stats{uint64_t calls=0,present=0,missing=0,docs=0,atoms=0,components=0,cuts=0;};
static Cell add(Cell a,Cell b){return {a.n+b.n,a.dl+b.dl,a.dh+b.dh,a.vl+b.vl,a.vh+b.vh};}
static Cell sub(Cell a,Cell b){return {a.n-b.n,a.dl-b.dl,a.dh-b.dh,a.vl-b.vl,a.vh-b.vh};}
static bool bound(Box q,int64_t S){return 0<=q.lo&&q.lo<=q.hi&&q.hi<=S;}
static Cell cell(Box q,int64_t S,bool y){
 auto v=[&](int64_t x){return U(x)*U(S-x);};
 U a=v(q.lo),b=v(q.hi),c=v(std::max(q.lo,std::min(S/2,q.hi)));
 return {1,int64_t(y)*S-q.hi,int64_t(y)*S-q.lo,int64_t(std::min(a,b)/S),int64_t((c+S-1)/S)};
}
static double score(const Cell& c,double S){
 // Conservative source priority envelope optimum (numeric proposal).
 double d=std::max(double(c.dl),-double(c.dh))/S,v=double(c.vh)/S;
 if(d<=0)return 0.;
 double r=v>0?std::min(S-1,1+d/v):S-1;
 return ((d+v)*std::log(r)-v*(r-1))/std::log(2.);
}
static double score4(const Cell* a,double S){double z=0;for(int h=0;h<4;h++)z+=score(a[h],S);return z;}
static bool geom(const uint8_t*raw,const Box*q,const Box*m,const uint32_t*parent,uint64_t N,const uint64_t*O,uint64_t docs,const uint8_t*mask,unsigned bits){
 return raw&&q&&m&&parent&&O&&mask&&O[0]==0&&O[docs]==N&&bits>=2&&bits<=62&&N<=uint64_t(INT64_MAX)/(uint64_t(1)<<bits);
}
struct Part{size_t a,b;Split split;};
static Part best_split(const std::vector<Rec>&v,size_t a,size_t b,double S){
 Cell L[4]{},R[4]{};for(size_t i=a;i<b;i++)R[v[i].h]=add(R[v[i].h],v[i].c);
 double base=score4(R,S);Split z{};uint64_t m=0;
 for(size_t i=a;i+1<b;i++){
  L[v[i].h]=add(L[v[i].h],v[i].c);R[v[i].h]=sub(R[v[i].h],v[i].c);m=std::max(m,v[i].hi);
  if(m>=v[i+1].lo)continue;double gain=score4(L,S)+score4(R,S)-base;
  if(gain>z.gain){z={m,v[i+1].lo,gain,uint64_t(i+1-a),uint64_t(b-i-1)};}
 }
 return {a,b,z};
}
extern "C" int confidence_cut_proposals(const uint8_t*raw,const Box*q,const Box*m,const uint32_t*parent,uint64_t N,const uint64_t*O,uint64_t docs,const uint8_t*mask,unsigned bits,Split*out,uint64_t capacity,Stats* st)try{
 if(!geom(raw,q,m,parent,N,O,docs,mask,bits)||!out||!capacity||!st)return 1;
 const int64_t S=int64_t(1)<<bits;Stats s{};std::vector<Rec>v;
 auto g=[&](uint8_t y){return bool((mask[y>>3]>>(y&7))&1);};
 for(uint64_t d=0;d<docs;d++){
  uint64_t a=O[d],b=O[d+1];if(a>b||b>N)return 1;++s.docs;
  for(uint64_t i=a;i<b;i++){uint32_t p=parent[i];if(p==UINT32_MAX)continue;++s.calls;
   if(i<a+2||!bound(q[i],S))return 2;if(p==UINT32_MAX-1){++s.missing;continue;}if(p<a+1||p>=i-1)return 2;++s.present;
   Box z=m[p];if(z.lo<-S||z.hi>S||z.lo>z.hi)return 2;
   v.push_back({uint64_t(S)-uint64_t(z.hi),uint64_t(S)-uint64_t(z.lo),uint32_t(2*g(raw[i-1])+g(raw[p])),cell(q[i],S,g(raw[i]))});
  }
 }
 std::sort(v.begin(),v.end(),[](const Rec&a,const Rec&b){return a.lo<b.lo||a.lo==b.lo&&a.hi<b.hi;});s.atoms=v.size();
 uint64_t hi=0;bool first=true;for(auto&x:v){if(first||x.lo>hi)++s.components;hi=std::max(hi,x.hi);first=false;}
 if(v.empty()){*st=s;return 0;}
 std::vector<Part>A{best_split(v,0,v.size(),double(S))};
 // Adaptive ordered partition path. Stop if no positive source
 // envelope increment; capacity is caller-resource bound, not exclusion.
 while(s.cuts<capacity){
  auto it=std::max_element(A.begin(),A.end(),[](const Part&x,const Part&y){return x.split.gain<y.split.gain;});
  if(it==A.end()||it->split.gain<=0||!it->split.left||!it->split.right)break;
  Part p=*it;out[s.cuts++]=p.split;size_t mid=p.a+p.split.left;*it=best_split(v,p.a,mid,double(S));A.push_back(best_split(v,mid,p.b,double(S)));
 }
 *st=s;return 0;
}catch(...){return 3;}
extern "C" int confidence_leaf_moments(const uint8_t*raw,const Box*q,const Box*m,const uint32_t*parent,const uint32_t*leaf,uint64_t N,const uint64_t*O,uint64_t docs,const uint8_t*mask,unsigned bits,const uint64_t*cuts,uint64_t nc,uint64_t leaves,Cell*out,Stats*st)try{
 if(!geom(raw,q,m,parent,N,O,docs,mask,bits)||!leaf||!out||!st||!leaves||nc&& !cuts)return 1;
 const int64_t S=int64_t(1)<<bits;uint64_t k=nc+1;if(k==0||k>(SIZE_MAX/2-1)/2||leaves>SIZE_MAX/(2*(2*k+1)*sizeof(Cell)))return 1;
 for(uint64_t j=0;j<nc;j++)if(!cuts[j]||cuts[j]>uint64_t(2)*S||(j&&cuts[j-1]>=cuts[j]))return 1;
 Stats s{};s.cuts=nc;auto g=[&](uint8_t y){return bool((mask[y>>3]>>(y&7))&1);};const uint64_t width=2*k+1;
 for(uint64_t d=0;d<docs;d++){
  uint64_t a=O[d],b=O[d+1];if(a>b||b>N)return 1;++s.docs;
  for(uint64_t i=a;i<b;i++){
   uint32_t p=parent[i],v=leaf[i];if(v>=leaves)return 2;if(p==UINT32_MAX)continue;++s.calls;
   if(i<a+2||!bound(q[i],S))return 2;
   uint64_t j=2*k;
   if(p==UINT32_MAX-1)++s.missing;
   else{
    if(p<a+1||p>=i-1)return 2;++s.present;Box z=m[p];if(z.lo<-S||z.hi>S||z.lo>z.hi)return 2;
    const uint64_t l=uint64_t(S)-uint64_t(z.hi),h=uint64_t(S)-uint64_t(z.lo);
    uint64_t c=nc?std::upper_bound(cuts,cuts+nc,l)-cuts:0,e=nc?std::upper_bound(cuts,cuts+nc,h)-cuts:0;
    // Cuts encoded in 2S-grid coordinates, certified with exact
    // closed support; equality belongs to upper code.
    if(c!=e)return 4;j=uint64_t(g(raw[p]))*k+c;
   }
   uint64_t x=uint64_t(v)*2*width+uint64_t(g(raw[i-1]))*width+j;out[x]=add(out[x],cell(q[i],S,g(raw[i])));
  }
 }
 *st=s;return 0;
}catch(...){return 3;}
