#include "pda_device_core.h"
#include <bits/stdc++.h>
using namespace std;
struct File{ifstream f;File(string p):f(p,ios::binary){}template<class T>T take(){T v;f.read((char*)&v,sizeof(v));assert(f);return v;}template<class T>vector<T>many(size_t n){vector<T>v(n);f.read((char*)v.data(),n*sizeof(T));assert(f);return v;}};
template<class C> void run(PdaPlan p,PU seed,string prompt,int pre,int gen,string output,string ledger){
 size_t R=size_t(p.K+1)*p.S;vector<C>N(R),counts(R*256);PdaState s{(uint32_t)p.K,0,seed};ifstream in(prompt,ios::binary);ofstream f(ledger);ofstream o(output,ios::binary);
 auto step=[&](int y){PdaFactor v;assert(pda_factor(p,s,N.data(),counts.data(),y,v));f<<v.q<<" "<<v.s<<" "<<y<<" "<<v.n<<" "<<v.c<<" "<<v.b<<" "<<v.a<<" "<<v.k<<endl;assert(pda_observe(p,s,N.data(),counts.data(),y));};
 for(int t=0;t<pre;t++){int y=in.get();assert(y>=0);step(y);}for(int t=0;t<gen;t++){int y=pda_scalar_draw(p,s,N.data(),counts.data());assert(y>=0);step(y);o.put(y);}
 cout<<"{\"prefix\":"<<pre<<",\"generated\":"<<gen<<",\"counter_bytes\":"<<sizeof(C)<<",\"dense_count_bytes\":"<<R*257*sizeof(C)<<",\"final_q\":"<<s.q<<",\"final_s\":"<<s.s<<"}"<<endl;
}
int main(int argc,char**argv){assert(argc==8);File f(argv[1]);assert(f.take<uint32_t>()==0x31504450);int K=f.take<uint32_t>(),M=f.take<uint32_t>(),S=f.take<uint32_t>(),root=f.take<uint32_t>(),w=f.take<uint32_t>(),cw=f.take<uint32_t>();PU H=f.take<PU>();
 vector<uint16_t>g16;vector<uint32_t>g32;if(w==2)g16=f.many<uint16_t>(size_t(K)*256);else{assert(w==4);g32=f.many<uint32_t>(size_t(K)*256);}
 auto out=f.many<uint32_t>(K);auto tickets=f.many<uint8_t>(size_t(M+1)*255),graph=f.many<uint8_t>(size_t(S)*256);auto e=f.many<int16_t>(K+1);assert(f.f.peek()==EOF);
 PdaPlan p{K,M,S,root,w,g16.data(),g32.data(),out.data(),tickets.data(),graph.data(),e.data()};int pre=stoi(argv[3]),gen=stoi(argv[4]);assert(PU(pre)+gen<=H);PU seed=stoull(argv[7]);
 if(cw==2)run<uint16_t>(p,seed,argv[2],pre,gen,argv[5],argv[6]);else if(cw==4)run<uint32_t>(p,seed,argv[2],pre,gen,argv[5],argv[6]);else if(cw==8)run<uint64_t>(p,seed,argv[2],pre,gen,argv[5],argv[6]);else assert(false);
}
