#include "predictive_dfa_lib.hpp"
Graph readGraph(string p,Bay const&B){ifstream f(p,ios::binary);vector<uint8_t>w((istreambuf_iterator<char>(f)),{});assert(w.size()>=7&&string(w.begin(),w.begin()+4)=="PDA1");int n=w[4]|w[5]<<8;assert(n==B.wire.size()&&equal(B.wire.begin(),B.wire.end(),w.begin()+6));size_t j=6+n;int S=w[j++];assert(S>=2);Graph G{vector<array<uint8_t,256>>(S)};for(int k=0;k<S;k++){int d=w[j++],z=w[j++];assert(d<S);G.f[k].fill(d);for(int i=0;i<z;i++){int a=w[j++],b=w[j++];assert(b<S);G.f[k][a]=b;}}assert(j==w.size()&&pack(G,B)==w);return G;}
struct Edit{int s,q,y,v;};
int step(Graph const&G,Edit e,int s,int q,int y){return s==e.s&&q==e.q&&y==e.y?e.v:G.f[s][y];}
vector<uint8_t> pack_edit(Graph const&G,Bay const&B,Edit e){auto inner=pack(G,B);assert(inner.size()<65536);vector<uint8_t>r={'P','D','C','1',(uint8_t)inner.size(),(uint8_t)(inner.size()>>8)};r.insert(r.end(),inner.begin(),inner.end());r.push_back(1);r.push_back(0);r.push_back(e.s);r.push_back(e.q&255);r.push_back(e.q>>8);r.push_back(e.y);r.push_back(e.v);return r;}
vector<Rat> direct(Graph const&G,Bay const&B,Edit e,Hist&h){int S=G.f.size(),L=qy.size(),s=0;h={vector<uint32_t>((size_t)S*L),vector<uint32_t>((size_t)S*K)};vector<Rat>r;
 for(int t=0;t<T;t++){auto[q,y,b]=x[t];int e0=B.e[q];assert(e0>=-43&&e0<=62);V a=e0>=0?(V)1<<e0:1,k=e0<0?(V)1<<(-e0):1;auto&n=h.N[(size_t)s*K+q];auto&c=h.C[(size_t)s*L+cell[t]];V z=a+k*n,v=a*b+((k*c)<<64);assert(z<=((V)-1>>64));r.push_back({v,z<<64});n++;c++;s=step(G,e,s,q,y);}return r;}
struct Delta{
 vector<int>d,marks,touched;int gen=0;
 Delta(size_t n):d(n),marks(n){}
 void reset(){gen++;touched.clear();assert(gen>0);}
 void add(int x,int v){if(marks[x]!=gen){marks[x]=gen;d[x]=0;touched.push_back(x);}d[x]+=v;}
};
int main(int argc,char**argv){assert(argc==6);auto st=chrono::steady_clock::now();auto elapsed=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};double budget=stod(argv[5]);readEvents(argv[1]);Bay B=readBay(argv[2]);Graph G=readGraph(argv[3],B);prep(B);tables(B);int S=G.f.size(),L=qy.size();auto H=hist(G);double bl=loss(G,H);int bw=pack(G,B).size();auto old=dfaRat(G,B);
 vector<int>base(T+1);map<uint32_t,vector<int>>pos;for(int t=0;t<T;t++){auto[q,y,b]=x[t];int s=base[t];uint32_t z=((s*K+q)<<8)|y;pos[z].push_back(t);base[t+1]=G.f[s][y];}
 Delta dc((size_t)S*L),dn((size_t)S*K);U totalsteps=0,totalc=0,totaln=0,tried=0;bool timeout=false;double best=bl+8*bw;Edit win{-1,-1,-1,-1};Hist winh;U winsteps=0;double t0=elapsed();
 for(auto const&[id,occ]:pos){int y=id&255,q=(id>>8)%K,a=(id>>8)/K;assert(a<S&&q<K);for(int v=0;v<S;v++)if(v!=G.f[a][y]){
  if(elapsed()>budget){timeout=true;break;}Edit e{a,q,y,v};dc.reset();dn.reset();int cursor=0;U steps=0;
  for(int t:occ){if(t<cursor)continue;assert(base[t]==a);int j=t+1,s=v;
   // First divergence on actual edited use. While different, apply every
   // actual counterfactual use (including ones absent from baseline list).
   while(j<T&&s!=base[j]){auto [q1,y1,b1]=x[j];int old=base[j];dc.add(old*L+cell[j],-1);dc.add(s*L+cell[j],1);dn.add(old*K+q1,-1);dn.add(s*K+q1,1);s=step(G,e,s,q1,y1);j++;steps++;}
   cursor=j;
  }
  long double change=0;for(int i:dc.touched){int c=H.C[i],z=c+dc.d[i];assert(z>=0&&z<(int)num[i%L].size());change-=num[i%L][z]-num[i%L][c];}
  for(int i:dn.touched){int c=H.N[i],z=c+dn.d[i];assert(z>=0&&z<(int)den[i%K].size());change+=den[i%K][z]-den[i%K][c];}
  auto w=pack_edit(G,B,e);double l=bl+change+8*w.size();tried++;totalsteps+=steps;totalc+=dc.touched.size();totaln+=dn.touched.size();
  if(l<best){best=l;win=e;winsteps=steps;winh=H;for(int i:dc.touched)winh.C[i]+=dc.d[i];for(int i:dn.touched)winh.N[i]+=dn.d[i];}
 }if(timeout)break;}
 cout<<setprecision(15)<<"{\"events\":"<<T<<",\"states\":"<<S<<",\"observed_transition_signatures\":"<<pos.size()<<",\"full_menu\":"<<pos.size()*(S-1)<<",\"evaluated\":"<<tried<<",\"complete_menu\":"<<(timeout?"false":"true")<<",\"active_divergent_rows\":"<<totalsteps<<",\"touched_count_cells\":"<<totalc<<",\"touched_total_cells\":"<<totaln<<",\"setup_seconds\":"<<t0<<",\"rank_seconds\":"<<elapsed()-t0;
 if(win.s>=0){Hist h;auto r=direct(G,B,win,h);assert(h.C==winh.C&&h.N==winh.N);double l=rloss(r);assert(abs(l-loss(G,h))<1e-6);auto w=pack_edit(G,B,win);int c=compare(old,bw,r,w.size());
  cout<<",\"selected_state\":"<<win.s<<",\"selected_context\":"<<win.q<<",\"selected_symbol\":"<<win.y<<",\"selected_dest\":"<<win.v<<",\"selected_active_rows\":"<<winsteps<<",\"old_bits\":"<<bl<<",\"new_bits\":"<<l<<",\"old_wire\":"<<bw<<",\"new_wire\":"<<w.size()<<",\"exact_paid_sign\":"<<c<<",\"direct_count_parity\":true";
  if(c>0){ofstream f(argv[4],ios::binary);f.write((char*)w.data(),w.size());}
 }else cout<<",\"no_positive_proposal\":true";
 cout<<",\"seconds\":"<<elapsed()<<"}"<<endl;
}
