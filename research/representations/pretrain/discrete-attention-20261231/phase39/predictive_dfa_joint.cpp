#include "predictive_dfa_lib.hpp"
Graph graphread(string p,Bay const&B){ifstream f(p,ios::binary);vector<uint8_t>w((istreambuf_iterator<char>(f)),{});assert(w.size()>=7&&string(w.begin(),w.begin()+4)=="PDA1");int n=w[4]|w[5]<<8;assert(n==B.wire.size()&&equal(B.wire.begin(),B.wire.end(),w.begin()+6));size_t j=6+n;int S=w[j++];assert(S>=2);Graph G{vector<array<uint8_t,256>>(S)};for(int k=0;k<S;k++){assert(j+2<=w.size());int d=w[j++],z=w[j++];assert(d<S);G.f[k].fill(d);set<int>seen;for(int i=0;i<z;i++){assert(j+2<=w.size());int a=w[j++],b=w[j++];assert(b<S&&seen.insert(a).second);G.f[k][a]=b;}}assert(j==w.size()&&pack(G,B)==w);return G;}
void save(string p,Graph const&G,Bay const&B){auto w=pack(G,B);ofstream f(p+".tmp",ios::binary);f.write((char*)w.data(),w.size());f.close();assert(!rename((p+".tmp").c_str(),p.c_str()));}
Bay concentration(Hist const&H,int S,int cap){
 int L=qy.size();int logT=0;for(U t=T;t;t>>=1)logT++;int lo=-(126-64-logT),hi=126-64;assert(lo<=0&&hi>=0);int E=hi-lo+1;
 vector<vector<long double>>V(E,vector<long double>(K));vector<int>besti(K);vector<long double>best(K,INFINITY);
 for(int e=lo;e<=hi;e++){long double lam=ldexpl((long double)1,e);auto&v=V[e-lo];
  for(int s=0;s<S;s++){for(int q=0;q<K;q++)for(uint32_t i=0;i<H.N[s*K+q];i++)v[q]+=log2l(lam+i);
   for(int k=0;k<L;k++){int q=qy[k].first;long double p=lam*ldexpl((long double)bv[k],-64);for(uint32_t i=0;i<H.C[s*L+k];i++)v[q]-=log2l(p+i);}}
  for(int q=0;q<K;q++)if(v[q]<best[q]){best[q]=v[q];besti[q]=e;}
 }
 assert(cap>=8);int maxov=(cap-8)/4;long double opt=INFINITY;Bay B;
 for(int e=lo;e<=hi;e++){vector<pair<long double,int>>ids;long double p=64;auto&v=V[e-lo];for(int q=0;q<K;q++){p+=v[q];long double g=v[q]-best[q]-32;if(g>0)ids.push_back({g,q});}
  sort(ids.begin(),ids.end(),greater<>());if((int)ids.size()>maxov)ids.resize(maxov);for(auto [g,q]:ids)p-=g;if(p>=opt)continue;opt=p;B.e.assign(K,e);for(auto [g,q]:ids)B.e[q]=besti[q];
  auto add16=[](vector<uint8_t>&r,int x){r.push_back(x&255);r.push_back((x>>8)&255);};B.wire={'B','A','S','1'};add16(B.wire,e);add16(B.wire,ids.size());sort(ids.begin(),ids.end(),[](auto a,auto b){return a.second<b.second;});for(auto [g,q]:ids){add16(B.wire,q);add16(B.wire,B.e[q]);}
 }
 assert(B.wire.size()<=size_t(cap));return B;
}
Graph mergeGraph(Graph G,int a,int b){assert(a!=b&&a>=0&&b>=0&&a<(int)G.f.size()&&b<(int)G.f.size()); // keep initial state index0
 for(auto&f:G.f)for(auto&v:f){if(v==a)v=b;if(v>a)v--;}G.f.erase(G.f.begin()+a);return G;}
int main(int argc,char**argv){assert(argc==8);auto st=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};double budget=stod(argv[6]);int cap=stoi(argv[7]);readEvents(argv[1]);Bay B=readBay(argv[2]);Graph cur=graphread(argv[3],B);auto strong=vector<Rat>();int strongw=B.wire.size();Model it=readModel(argv[4]);auto ir=atrat(it);prep(B); // dfaRat needs cell mapping; recompute below
 strong=dfaRat(off(),B);tables(B);auto old=dfaRat(cur,B);int ow=pack(cur,B).size();double oldloss=rloss(old),certtime=3.076;
 cout<<setprecision(15)<<"INIT states "<<cur.f.size()<<" loss "<<oldloss<<" wire "<<ow<<" budget "<<budget<<" cap "<<cap<<endl;
 vector<int>freq(256);for(auto e:x)freq[e.y]++;
 int rounds=0,totaltried=0;while(elapsed()+certtime<budget){bool improved=false;int S=cur.f.size();double best=oldloss+8*ow;Graph win;int wt=-1,wy=-1,wa=-1,wv=-1,tried=0;bool timed=false;auto trial=[&](Graph G,int ty,int y,int a,int v){if(timed)return;if(elapsed()+certtime>=budget){timed=true;return;}auto w=pack(G,B);if((int)w.size()>cap)return;tried++;double l=loss(G,hist(G)),sc=l+8*w.size();if(sc<best){best=sc;win=move(G);wt=ty;wy=y;wa=a;wv=v;}};
  for(int a=0;a<S&&!timed;a++)for(int y=0;y<256&&!timed;y++)if(freq[y]){
   for(int v=0;v<S;v++)if(v!=cur.f[a][y]){auto G=cur;G.f[a][y]=v;trial(move(G),0,y,a,v);}
   if(S<255)for(int ty=1;ty<=3;ty++){auto G=cur;auto row=cur.f[a];if(ty>=2)for(auto&v:row)if(v==a)v=S;if(ty==3)row[y]=a;G.f[a][y]=S;G.f.push_back(row);trial(move(G),ty,y,a,S);}
  }
  for(int a=1;a<S&&!timed;a++)for(int b=0;b<S;b++)if(a!=b)trial(mergeGraph(cur,a,b),4,-1,a,b);
  totaltried+=tried;cout<<"GRAPH rank "<<rounds<<" tried "<<tried<<" completed "<<!timed<<" type "<<wt<<" y "<<wy<<" a "<<wa<<" v "<<wv<<" wall "<<elapsed()<<endl;
  if(timed)break;
  if(wt>=0){auto h=dfaRat(win,B);int w=pack(win,B).size();double cst=elapsed();int c=compare(old,ow,h,w);certtime=elapsed()-cst;cout<<"GRAPH_CERT sign "<<c<<" old "<<oldloss<<" new "<<rloss(h)<<" ow "<<ow<<" nw "<<w<<" wall "<<elapsed()<<endl;if(c>0){cur=move(win);old=move(h);ow=w;oldloss=rloss(old);improved=true;save(argv[5],cur,B);}}
  if(elapsed()+certtime>=budget)break;
  int extra=pack(cur,B).size()-B.wire.size();auto h=hist(cur);double cst=elapsed();Bay b=concentration(h,cur.f.size(),cap-extra);auto nh=dfaRat(cur,b);int nw=pack(cur,b).size();double fit=elapsed()-cst;int c=compare(old,ow,nh,nw);double comp=elapsed()-cst-fit;certtime=comp;cout<<"CONCENTRATION sign "<<c<<" old "<<oldloss<<" new "<<rloss(nh)<<" ow "<<ow<<" nw "<<nw<<" fit "<<fit<<" cert "<<comp<<" wall "<<elapsed()<<endl;
  if(c>0){B=move(b);old=move(nh);ow=nw;oldloss=rloss(old);tables(B);save(argv[5],cur,B);improved=true;}
  rounds++;if(!improved)break;
 }
 cout<<"RESULT states "<<cur.f.size()<<" loss "<<oldloss<<" wire "<<ow<<" rounds "<<rounds<<" total_graph_menu "<<totaltried<<" exact_vs_frozen_BAS1 "<<compare(strong,strongw,old,ow)<<" exact_vs_IAT1 "<<compare(ir,wire(it),old,ow)<<" wall "<<elapsed()<<endl;
}
