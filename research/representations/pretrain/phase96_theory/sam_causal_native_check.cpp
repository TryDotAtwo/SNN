#include "sam_causal.hpp"
// Source-only native parity control for sam_causal.hpp.
#include <map>
#include <string>
#include <iostream>
#include <cmath>
#include <cstdlib>
using namespace kat_sam;
using Row=std::map<unsigned,U>;
using Ctx=std::map<std::string,Row>;
void req(bool b){if(!b)throw std::runtime_error("native SAM check");}
CF brute(const std::string&raw,const std::string&w,U m,U r,U K){
 CF z;
 for(U e=w.size();e<=m;e++)if(raw.compare(e-w.size(),w.size(),w)==0){
  z.count++;z.total+=std::min<U>(K-r+1,m+1-e);
 }
 return z;
}
bool same(CF a,CF b){return a.count==b.count&&a.total==b.total;}
struct PPM{
 Ctx C{{"",{}}};U used=2,drop=0;UI D,limit;
 PPM(UI d,UI l):D(d),limit(l){}
 void observe(const std::string&raw,unsigned c){
  for(U j=0;j<=std::min<U>(D,raw.size());j++){
   std::string k=raw.substr(raw.size()-j,j);auto i=C.find(k);
   if(i==C.end()){
    if(used+2>limit){drop++;break;}used+=2;i=C.emplace(k,Row{}).first;
   }
   auto a=i->second.find(c);
   if(a!=i->second.end())a->second++;
   else if(used<limit){used++;i->second[c]=1;}
   else drop++;
  }
 }
 std::vector<Row> rows(const std::string&raw){
  std::vector<Row>Z;for(U j=0;j<=std::min<U>(D,raw.size());j++){auto i=C.find(raw.substr(raw.size()-j,j));if(i==C.end())break;Z.push_back(i->second);}
  return Z;
 }
};
struct TreeCheck{UI sz,c,h;};
TreeCheck avlcheck(const AVL&T,UI v,UI p){
 if(!v)return {0,0,0};
 const auto&x=T.N[v];req(x.p==p);auto a=avlcheck(T,x.l,v),b=avlcheck(T,x.r,v);
 req(std::abs(int(a.h)-int(b.h))<=1 && x.size==a.sz+b.sz+1 && x.count==a.c+b.c+x.own && x.h==std::max(a.h,b.h)+1);
 return {x.size,x.count,x.h};
}
int main(){
 U checks=0,clones=0;
 for(UI mask=0;mask<64;mask++)for(UI limit:{3,5,12,100}){
  Index<uint8_t>A(16,4,8,3,limit,Index<uint8_t>::needed(16,4,8,3));PPM P(3,limit);std::string raw;
  for(unsigned i=0;i<6;i++){
   unsigned c=(mask>>i)&1;P.observe(raw,c);A.append(c);raw.push_back(char(c));U t=raw.size();req(A.used==P.used&&A.dropped==P.drop);
   req(avlcheck(A.euler,A.euler.root,0).c==t);
   std::vector<Row>R;A.ppm_contexts([&](UI j,UI v){Row q;A.ppm_items(j,v,[&](unsigned a,U n){q[a]=n;});R.push_back(q);});req(R==P.rows(raw));checks++;
   for(UI l=1;l<=t;l++){UI v=0;for(U j=t-l;j<t;j++)v=A.go(v,uint8_t(raw[j]));req(v&&v==A.suffix(l));checks++;}
   for(UI l=0;l<4&&l<=t;l++){
    U m=t-l,r=l+1;
    for(unsigned a=0;a<4;a++){
     std::string w=raw.substr(m,l)+char(a);req(same(A.base(l,a),brute(raw,w,m,r,4)));checks++;
     std::map<unsigned,CF>C;A.context1(l,a,[&](unsigned k,CF z){req(!C.count(k));C[k]=z;});
     if(m)for(unsigned k=0;k<4;k++){req(same(C[k],brute(raw,std::string(1,char(k))+w,m,r,4)));checks++;}
     for(U d=1;d<=3;d++){CF z=m>=d?brute(raw,raw.substr(m-d,d)+w,m,r,4):CF{};req(same(A.context_raw(l,d,a),z));checks++;}
    }
   }
   std::map<unsigned,U>D;A.denom1([&](unsigned c,U n){D[c]=n;});for(unsigned c=0;c<4;c++){req(D[c]==brute(raw,std::string(1,char(c)),t-1,1,4).total);checks++;}
   for(U d=1;d<=3;d++){req(A.denom_raw(d)==(t>=d?brute(raw,raw.substr(t-d,d),t-1,1,4).total:0));checks++;}
  }
  clones+=A.clones;
 }
 Index<uint8_t>B(4096,16,17,5,1000000,Index<uint8_t>::needed(4096,16,17,5));U x=0x9e3779b97f4a7c15ULL;
 for(unsigned i=0;i<4096;i++){x^=x<<13;x^=x>>7;x^=x<<17;B.append(x&31);}
 req(avlcheck(B.euler,B.euler.root,0).c==4096);
 std::cout<<"checks "<<checks<<" clones "<<clones<<" states "<<B.S.size()<<" edges "<<B.E.size()-1<<" tokens "<<B.euler.N.size()-1<<" payload "<<B.payload()<<"\n";
 return 0;
}
