// Exact selected-context counts; leave-one-complete-story count removal.
// Numerical long-double source calibration, not a certified log enclosure.
#include <array>
#include <vector>
#include <queue>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <iomanip>
struct Node{std::array<int32_t,256>n;int32_t fail=0;std::vector<uint32_t>out;Node(){n.fill(-1);}};
template<class T>T rd(std::istream&x){T z;x.read((char*)&z,sizeof(T));if(!x)throw std::runtime_error("read");return z;}
int main(int argc,char**argv){
 if(argc!=4)throw std::runtime_error("rows raw offsets");
 std::ifstream f(argv[1],std::ios::binary);uint32_t R=rd<uint32_t>(f);std::vector<std::string>key(R);std::vector<uint64_t>u(size_t(R)*256);std::vector<Node>T(1);
 for(uint32_t r=0;r<R;r++){uint32_t n=rd<uint32_t>(f);key[r].resize(n);f.read(key[r].data(),n);if(!f)throw std::runtime_error("context");int32_t v=0;for(unsigned char c:key[r]){int32_t z=T[v].n[c];if(z<0){z=T.size();T[v].n[c]=z;T.emplace_back();}v=z;}T[v].out.push_back(r);
  uint32_t m=rd<uint32_t>(f);for(uint32_t i=0;i<m;i++){uint8_t c=rd<uint8_t>(f);u[size_t(r)*256+c]=rd<uint64_t>(f);}}
 std::unordered_map<std::string,int32_t>idx;std::vector<int32_t>parent(R,-1);for(uint32_t r=0;r<R;r++){for(int d=int(key[r].size())-1;d>=0;d--){auto it=idx.find(key[r].substr(key[r].size()-d));if(it!=idx.end()){parent[r]=it->second;break;}}idx.emplace(key[r],r);}
 std::queue<int32_t>q;for(int c=0;c<256;c++){int32_t v=T[0].n[c];if(v<0)T[0].n[c]=0;else{T[v].fail=0;for(auto x:T[0].out)T[v].out.push_back(x);q.push(v);}}
 while(!q.empty()){int32_t a=q.front();q.pop();for(int c=0;c<256;c++){int32_t v=T[a].n[c];if(v<0)T[a].n[c]=T[T[a].fail].n[c];else{T[v].fail=T[T[a].fail].n[c];for(auto x:T[T[v].fail].out)T[v].out.push_back(x);q.push(v);}}}
 std::ifstream rawf(argv[2],std::ios::binary);std::string raw((std::istreambuf_iterator<char>(rawf)),{});std::ifstream oo(argv[3],std::ios::binary);uint32_t nd=rd<uint32_t>(oo);std::vector<uint32_t>off(nd+1);for(auto&x:off)x=rd<uint32_t>(oo);if(off[0]||off.back()!=raw.size())throw std::runtime_error("offsets");
 std::vector<uint32_t>C(size_t(R)*256);uint64_t matches=0;
 for(uint32_t d=0;d<nd;d++){int32_t state=0;for(uint32_t i=off[d];i<off[d+1];i++){unsigned y=(unsigned char)raw[i];for(auto r:T[state].out){++C[size_t(r)*256+y];++matches;}state=T[state].n[y];}}
 std::vector<uint32_t>fac(R);std::vector<uint64_t>N(R);std::vector<uint32_t>types(R);uint64_t maxN=1;uint32_t maxT=1;
 for(uint32_t r=0;r<R;r++){uint32_t g=1,m=0;for(unsigned y=0;y<256;y++)m=std::max(m,C[size_t(r)*256+y]);while(true){bool ok=true;for(unsigned y=0;y<256;y++)if(C[size_t(r)*256+y]/g!=u[size_t(r)*256+y]){ok=false;break;}if(ok)break;if(g>m)throw std::runtime_error("weights mismatch");g*=2;}fac[r]=g;for(unsigned y=0;y<256;y++){auto z=u[size_t(r)*256+y];N[r]+=z;types[r]+=z>0;}maxN=std::max(maxN,N[r]);maxT=std::max(maxT,types[r]);}
 int lo=-(int)ceil(log2((double)maxT));int hi=(int)ceil(log2((double)maxN))+1;std::vector<int>ks;ks.push_back(-1000000);for(int k=lo;k<=hi;k++)ks.push_back(k);std::vector<long double>loss(ks.size());
 std::vector<uint32_t>local(size_t(R)*256),stamp(size_t(R)*256);std::vector<long double>memo(size_t(R)*256);uint32_t epoch=0;uint64_t totalleaf=0;
 for(uint32_t d=0;d<nd;d++){
  std::vector<uint32_t>touched;std::unordered_map<uint32_t,uint32_t>leaf;std::vector<uint64_t>nn=N;std::vector<uint32_t>tt=types;int32_t state=0;
  for(uint32_t i=off[d];i<off[d+1];i++){unsigned y=(unsigned char)raw[i];const auto&v=T[state].out;uint32_t best=v[0];for(auto r:v){uint32_t k=r*256+y;if(!local[k])touched.push_back(k);++local[k];if(key[r].size()>key[best].size())best=r;}++leaf[best*256+y];++totalleaf;state=T[state].n[y];}
  for(auto k:touched){uint32_t r=k/256;uint64_t old=u[k],a=(C[k]-local[k])/fac[r];nn[r]-=old-a;if(old&&!a)--tt[r];}
  for(size_t j=0;j<ks.size();j++){
   ++epoch;int k=ks[j];auto lam=[&](uint32_t r)->uint64_t{if(k==-1000000)return 1;if(k>=0)return std::max<uint64_t>(1,uint64_t(tt[r])<<k);uint64_t a=uint64_t(1)<<(-k);return std::max<uint64_t>(1,(tt[r]+a-1)/a);};
   auto prob=[&](auto&&self,int32_t r,unsigned y)->long double{if(r<0)return 1.0L/256;uint32_t i=r*256+y;if(stamp[i]==epoch)return memo[i];uint64_t a=(C[i]-local[i])/fac[r],l=lam(r);long double p=(a+l*self(self,parent[r],y))/(nn[r]+l);stamp[i]=epoch;memo[i]=p;return p;};
   for(auto [i,n]:leaf)loss[j]-=n*log2l(prob(prob,i/256,i%256));
  }
  for(auto k:touched)local[k]=0;
 }
 std::cout<<"rows "<<R<<" nodes "<<T.size()<<" docs "<<nd<<" bytes "<<raw.size()<<" matches "<<matches<<" leaf "<<totalleaf<<" lo "<<lo<<" hi "<<hi<<"\n"<<std::setprecision(21);
 for(size_t j=0;j<ks.size();j++)std::cout<<ks[j]<<" "<<loss[j]<<"\n";
}
