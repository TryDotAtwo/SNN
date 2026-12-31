// Exact grouped source document counts for a fixed learned context dictionary.
#include <array>
#include <vector>
#include <queue>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <algorithm>
struct Node{std::array<int32_t,256> n;int32_t fail=0;std::vector<uint32_t>out;Node(){n.fill(-1);}};
uint32_t rd(std::istream&x){uint32_t z;x.read((char*)&z,4);if(!x)throw std::runtime_error("read");return z;}
int main(int argc,char**argv){
 if(argc<6||(argc-5)%2)throw std::runtime_error("contexts groups allout leafout group doc pairs");
 std::ifstream f(argv[1],std::ios::binary);uint32_t R=rd(f),G=std::stoul(argv[2]);std::vector<uint32_t>len(R);std::vector<Node>T(1);
 for(uint32_t r=0;r<R;r++){uint32_t n=rd(f);len[r]=n;int32_t v=0;for(uint32_t i=0;i<n;i++){unsigned char c;f.read((char*)&c,1);if(!f)throw std::runtime_error("context");int32_t z=T[v].n[c];if(z<0){z=T.size();T[v].n[c]=z;T.emplace_back();}v=z;}T[v].out.push_back(r);}
 std::queue<int32_t>q;for(int c=0;c<256;c++){int32_t v=T[0].n[c];if(v<0)T[0].n[c]=0;else{T[v].fail=0;for(auto x:T[0].out)T[v].out.push_back(x);q.push(v);}}
 while(!q.empty()){int32_t u=q.front();q.pop();for(int c=0;c<256;c++){int32_t v=T[u].n[c];if(v<0)T[u].n[c]=T[T[u].fail].n[c];else{T[v].fail=T[T[u].fail].n[c];for(auto x:T[T[v].fail].out)T[v].out.push_back(x);q.push(v);}}}
 std::vector<uint32_t>A(size_t(G)*R*256),L(A.size());uint64_t bytes=0,matches=0;
 for(int a=5;a+1<argc;a+=2){uint32_t g=std::stoul(argv[a]);if(g>=G)throw std::runtime_error("group");std::ifstream r(argv[a+1],std::ios::binary);if(!r)throw std::runtime_error("document");int32_t state=0;char c;
  while(r.get(c)){unsigned y=(unsigned char)c;auto&v=T[state].out;if(v.empty())throw std::runtime_error("root missing");uint32_t best=v[0];for(uint32_t row:v){++A[(size_t(g)*R+row)*256+y];++matches;if(len[row]>len[best])best=row;}++L[(size_t(g)*R+best)*256+y];++bytes;state=T[state].n[y];}
 }
 std::ofstream a(argv[3],std::ios::binary),l(argv[4],std::ios::binary);a.write((const char*)A.data(),A.size()*4);l.write((const char*)L.data(),L.size()*4);if(!a||!l)throw std::runtime_error("write");
 std::cout<<"rows "<<R<<" groups "<<G<<" nodes "<<T.size()<<" bytes "<<bytes<<" matches "<<matches<<"\n";
}
