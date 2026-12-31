// Exact grouped ALL-use arithmetic edit, IAT2. IAT1 baseline and ratio certifier.
#define main iat1_main
#include "integer_attention_train.cpp"
#undef main
struct H {int g;vector<int> h;vector<U> c;};
H import_h(Model m){assert(m.mode==2);return {m.g,vector<int>(m.d,2),m.c};}
int spread(H const&m){int n=0;for(int h:m.h)n+=abs(h);return n;}
int maxspread(){int b=0;for(U t=T-1;t;t>>=1)b++;return 56-b;} // sum Z < 2^56; denom Z<<72
H edit(H m,int j,int h){m.h[j]=h;if(h==0){m.h.erase(m.h.begin()+j);U mask=(1ULL<<j)-1;for(auto &c:m.c)c=(c&mask)|((c>>(j+1))<<j);}return m;}
int price(H const&m){int d=m.h.size();if(!d)return 7;bool old=all_of(m.h.begin(),m.h.end(),[](int h){return h==2;});return (old?7:6+d)+(K*d+7)/8;}
U w_h(H const&m,U a,U b){int e=0;for(int j=0;j<(int)m.h.size();j++){int h=m.h[j];bool eq=!((a^b)>>j&1);e+=h>=0?(eq?h:0):(eq?0:-h);}assert(e>=0&&e<=maxspread());return 1ULL<<e;}
void save_H(H const&m,string path){int d=m.h.size();if(!d){Model x;x.g=m.g;writeModel(x,path);return;}
 if(all_of(m.h.begin(),m.h.end(),[](int h){return h==2;})){Model x;x.d=d;x.g=m.g;x.mode=2;x.c=m.c;writeModel(x,path);return;}
 ofstream f(path,ios::binary);f.write("IAT2",4);f.put(m.g);f.put(d);for(int h:m.h){assert(h&&abs(h)<=127);f.put((uint8_t)(int8_t)h);}vector<uint8_t>b((K*d+7)/8);
 for(int i=0;i<K;i++)for(int j=0;j<d;j++)if(m.c[i]>>j&1)b[(i*d+j)/8]|=1<<((i*d+j)%8);f.write((char*)b.data(),b.size());assert(f);
}
H load_H(string path){ifstream f(path,ios::binary);char tag[4];f.read(tag,4);if(string(tag,4)=="IAT1")return import_h(readModel(path));
 assert(string(tag,4)=="IAT2");H m;m.g=f.get();int d=f.get();assert(d>0&&d<=63);for(int j=0;j<d;j++){int h=(int8_t)f.get();assert(h&&h>=-127);m.h.push_back(h);}
 vector<uint8_t>b((K*d+7)/8);f.read((char*)b.data(),b.size());assert(f&&f.peek()==EOF);m.c.resize(K);
 for(int i=0;i<K;i++)for(int j=0;j<d;j++)if(b[(i*d+j)/8]>>((i*d+j)%8)&1)m.c[i]|=1ULL<<j;return m;
}
struct Group {State total;vector<State>match;};
Group grouped(H const&m){int d=m.h.size();Group G{{vector<U>(T),vector<U>(T)},vector<State>(d,{vector<U>(T),vector<U>(T)})};
 vector<U>w((size_t)K*K),N(K),C((size_t)256*K);
 for(int q=0;q<K;q++)for(int k=0;k<K;k++)w[(size_t)q*K+k]=w_h(m,m.c[q],m.c[k]);
 U mask=(1ULL<<d)-1;
 for(int t=0;t<T;t++){auto[q,y,b]=x[t];U z=0,a=0;vector<U>zm(d),am(d);auto row=&w[(size_t)q*K];for(int k=0;k<K;k++)if(N[k]){
 U n=row[k]*N[k],v=row[k]*C[y*K+k];z+=n;a+=v;U bits=~(m.c[q]^m.c[k])&mask;while(bits){int j=__builtin_ctzll(bits);bits&=bits-1;zm[j]+=n;am[j]+=v;}}
 G.total.Z[t]=z;G.total.A[t]=a;assert(z<(1ULL<<56)&&a<=z);for(int j=0;j<d;j++){G.match[j].Z[t]=zm[j];G.match[j].A[t]=am[j];}N[q]++;C[y*K+q]++;}
 return G;}
U amended(U z,U zm,int delta,int old,int now){
 // Current integer scale max(0,-old); new scale max(0,-now).
 // Shift matching and mismatching groups separately, exact powers of two.
 int ds=max(0,-now)-max(0,-old),dm=ds+delta;
 auto shift=[](U v,int p){if(p>=0){assert(p<64&&((V)v<<p)<=MAX);return v<<p;}assert(-p<64&&!(v&((1ULL<<(-p))-1)));return v>>(-p);};
 U a=shift(z-zm,ds),b=shift(zm,dm);assert(a<=MAX-b);return a+b;
}
State candidate(Group const&G,H const&m,int j,int h){State s{vector<U>(T),vector<U>(T)};int old=m.h[j];for(int t=0;t<T;t++){s.Z[t]=amended(G.total.Z[t],G.match[j].Z[t],h-old,old,h);s.A[t]=amended(G.total.A[t],G.match[j].A[t],h-old,old,h);assert(s.Z[t]<(1ULL<<56)&&s.A[t]<=s.Z[t]);}return s;}
int main(int argc,char**argv){assert(argc==5);readEvents(argv[1]);H m=load_H(argv[2]);auto id=readModel(argv[3]);auto is=stats(id);cout<<setprecision(15);
 assert(spread(m)<=maxspread());auto G=grouped(m);cout<<"START T "<<T<<" K "<<K<<" d "<<m.h.size()<<" spread "<<spread(m)<<" maximum_exact_lane_spread "<<maxspread()<<" wire "<<price(m)<<" score "<<score(G.total,m.g)<<" wall "<<sec()<<endl;
 double best=score(G.total,m.g)+8*price(m);int jbest=-1,hbest=0,tried=0;
 for(int j=0;j<(int)m.h.size();j++){int old=m.h[j],B=maxspread()-(spread(m)-abs(old));for(int h=-B;h<=B;h++)if(h!=old){auto z=candidate(G,m,j,h);auto trial=edit(m,j,h);double v=score(z,m.g)+8*price(trial);tried++;if(v<best){best=v;jbest=j;hbest=h;}}}
 cout<<"RANK tried "<<tried<<" best_j "<<jbest<<" best_h "<<hbest<<" proposal_paid_loss "<<best<<" wall "<<sec()<<endl;
 if(jbest<0)return 0;auto z=candidate(G,m,jbest,hbest);H trial=edit(m,jbest,hbest);
 // Independent full grouped recomputation (same integer model, no edited stats).
 auto check=grouped(trial);assert(check.total.Z==z.Z&&check.total.A==z.A);
 trial.g=bestgate(z);int c=exactCompare(G.total,m.g,price(m),z,trial.g,price(trial));
 int ci=exactCompare(is,id.g,wire(id),z,trial.g,price(trial));
 cout<<"RESULT old_h "<<m.h[jbest]<<" new_h "<<hbest<<" old_loss "<<score(G.total,m.g)<<" new_loss "<<score(z,trial.g)<<" old_wire "<<price(m)<<" new_wire "<<price(trial)<<" gate "<<trial.g<<" exact_paid_vs_old "<<c<<" exact_paid_vs_identity "<<ci<<" full_recompute_pass 1 wall "<<sec()<<endl;
 if(c>0){save_H(trial,argv[4]);ifstream f(argv[4],ios::binary|ios::ate);assert(f.tellg()==price(trial));}return 0;
}
