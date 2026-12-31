// Learned arbitrary deterministic controller + exact count-integrated
// predictive head. Uses already-frozen BAS1 concentrations, not refitted.
#define main iat1_main
#include "integer_attention_train.cpp"
#undef main
struct Bay{vector<int>e;vector<uint8_t>wire;};
Bay readBay(string p){ifstream f(p,ios::binary);vector<uint8_t>w((istreambuf_iterator<char>(f)),{});assert(w.size()>=8&&string(w.begin(),w.begin()+4)=="BAS1");int16_t e=(uint16_t)w[4]|(uint16_t)w[5]<<8;int n=w[6]|w[7]<<8;assert(w.size()==8+4*n);Bay B{vector<int>(K,e),w};set<int> seen;for(int i=0;i<n;i++){int a=8+4*i,q=w[a]|w[a+1]<<8;int16_t v=(uint16_t)w[a+2]|(uint16_t)w[a+3]<<8;assert(q<K&&seen.insert(q).second);B.e[q]=v;}return B;}
struct Graph{vector<array<uint8_t,256>>f;};
Graph off(){return {vector<array<uint8_t,256>>(1)};}
vector<uint8_t> pack(const Graph&G,Bay const&B){
 int S=G.f.size();if(S==1)return B.wire;assert(S>=2&&S<=255&&B.wire.size()<=65535);
 vector<uint8_t>w{'P','D','A','1',(uint8_t)B.wire.size(),(uint8_t)(B.wire.size()>>8)};w.insert(w.end(),B.wire.begin(),B.wire.end());w.push_back(S);
 for(auto&f:G.f){vector<int>n(S);for(auto v:f){assert(v<S);n[v]++;}int d=max_element(n.begin(),n.end())-n.begin();int m=256-n[d];assert(m<=255);w.push_back(d);w.push_back(m);for(int y=0;y<256;y++)if(f[y]!=d){w.push_back(y);w.push_back(f[y]);}}
 return w;
}
struct Hist{vector<uint32_t>C,N;};
vector<int>cell;vector<pair<int,int>>qy;vector<U>bv;vector<int>nx,cy;vector<vector<long double>>num,den;
void prep(Bay const&B){
 vector<int>map(K*256,-1);nx.assign(K,0);cell.resize(T);
 for(int t=0;t<T;t++){auto[q,y,b]=x[t];int i=q*256+y;if(map[i]<0){map[i]=qy.size();qy.push_back({q,y});bv.push_back(b);cy.push_back(0);}int z=map[i];assert(b==bv[z]);cell[t]=z;cy[z]++;nx[q]++;}
}
void tables(Bay const&B){ num.resize(qy.size());den.resize(K);
 for(size_t i=0;i<qy.size();i++){long double a=ldexpl((long double)1,B.e[qy[i].first])*ldexpl((long double)bv[i],-64);num[i].resize(cy[i]+1);for(int j=0;j<cy[i];j++)num[i][j+1]=num[i][j]+log2l(a+j);}
 for(int q=0;q<K;q++){long double a=ldexpl((long double)1,B.e[q]);den[q].resize(nx[q]+1);for(int j=0;j<nx[q];j++)den[q][j+1]=den[q][j]+log2l(a+j);}
}
Hist hist(const Graph&G){int S=G.f.size(),L=qy.size(),s=0;Hist h{vector<uint32_t>((size_t)S*L),vector<uint32_t>((size_t)S*K)};
 for(int t=0;t<T;t++){auto[q,y,b]=x[t];h.C[(size_t)s*L+cell[t]]++;h.N[(size_t)s*K+q]++;s=G.f[s][y];}
 return h;
}
double loss(const Graph&G,Hist const&h){int S=G.f.size(),L=qy.size();long double z=0;for(int s=0;s<S;s++){for(int q=0;q<K;q++)z+=den[q][h.N[s*K+q]];for(int i=0;i<L;i++)z-=num[i][h.C[s*L+i]];}return z;}
vector<Rat> dfaRat(Graph const&G,Bay const&B){
 int S=G.f.size(),L=qy.size(),s=0;vector<U>N((size_t)S*K),C((size_t)S*L);vector<Rat>r;for(int t=0;t<T;t++){auto[q,y,b]=x[t];int e=B.e[q];assert(e>=-43&&e<=62);V a=e>=0?(V)1<<e:1,k=e<0?(V)1<<(-e):1;U&n=N[(size_t)s*K+q];U&c=C[(size_t)s*L+cell[t]];V z=a+k*n,v=a*b+((k*c)<<64);assert(z<=((V)-1>>64));r.push_back({v,z<<64});n++;c++;s=G.f[s][y];}return r;
}
vector<Rat> atrat(Model const&m){auto S=stats(m);vector<Rat>r;for(int t=0;t<T;t++)r.push_back(rat(x[t],S.Z[t],S.A[t],m.g));return r;}
int compare(const vector<Rat>&a,int wa,const vector<Rat>&b,int wb){Prod p,q;long long exp=8LL*(wa-wb);auto add=[&](V v,bool top){int k=ctz(v);exp+=top?k:-k;v>>=k;if(v>1)(top?p:q).mul(v);};for(int t=0;t<T;t++){auto u=a[t],v=b[t];if(u.n==v.n&&u.d==v.d)continue;add(v.n,true);add(u.d,true);add(u.n,false);add(v.d,false);}mpz_class P=p.get(),Q=q.get();if(exp>=0)P<<=exp;else Q<<=-exp;return mpz_cmp(P.get_mpz_t(),Q.get_mpz_t());}
double rloss(vector<Rat>const&r){long double z=0;for(auto p:r)z+=log2l((long double)p.d)-log2l((long double)p.n);return z;}
int main(int argc,char**argv){assert(argc==5);auto start=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};readEvents(argv[1]);auto B=readBay(argv[2]);auto it=readModel(argv[3]);auto I=atrat(it);prep(B);tables(B);
 Graph cur=off();auto old=dfaRat(cur,B);double raw=loss(cur,hist(cur));int ow=pack(cur,B).size();assert(abs(raw-rloss(old))<1e-6);cout<<setprecision(15)<<"BASE BAS1 loss "<<raw<<" wire "<<ow<<" distinct_qy "<<qy.size()<<" T "<<T<<" K "<<K<<" setup "<<elapsed()<<endl;
 // A single full structural proposal menu, with exact all-use path count.
 // General graph codecs allow every transition destination; birth lifts
 // self loops or clones the row, plus a coordinated return arc.
 vector<int>freq(256);for(auto e:x)freq[e.y]++;double best=raw+8*ow;Graph win;int wt=-1,wy=-1,wa=-1,wv=-1,tried=0;int S=cur.f.size();
 auto trial=[&](Graph G,int type,int y,int a,int v){tried++;auto w=pack(G,B);double l=loss(G,hist(G)),score=l+8*w.size();if(score<best){best=score;win=move(G);wt=type;wy=y;wa=a;wv=v;}};
 for(int a=0;a<S;a++)for(int y=0;y<256;y++)if(freq[y]){
  for(int v=0;v<S;v++)if(v!=cur.f[a][y]){auto G=cur;G.f[a][y]=v;trial(move(G),0,y,a,v);}
  if(S<255){for(int typ=1;typ<=3;typ++){auto G=cur;auto row=cur.f[a];if(typ>=2)for(auto&v:row)if(v==a)v=S;if(typ==3)row[y]=a;G.f[a][y]=S;G.f.push_back(row);trial(move(G),typ,y,a,S);}}
 }
 cout<<"RANK tried "<<tried<<" type "<<wt<<" symbol_id "<<wy<<" state "<<wa<<" dest "<<wv<<" display_paid_loss "<<best<<" wall "<<elapsed()<<endl;
 if(wt<0){cout<<"NO_PAID_PROPOSAL wall "<<elapsed()<<endl;return 0;}
 auto w=pack(win,B);auto r=dfaRat(win,B);double l=loss(win,hist(win));assert(abs(l-rloss(r))<1e-6);
 int c=compare(old,ow,r,w.size()),ci=compare(I,wire(it),r,w.size());
 cout<<"RESULT raw_loss "<<l<<" old_loss "<<raw<<" wire "<<w.size()<<" old_wire "<<ow<<" exact_paid_vs_BAS1 "<<c<<" exact_paid_vs_IAT1 "<<ci<<" count_integrated_vs_sequential_match 1 wall "<<elapsed()<<endl;
 if(c>0){ofstream f(argv[4],ios::binary);f.write((char*)w.data(),w.size());assert(f);}
 return 0;
}
