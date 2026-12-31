// Local emission proposal for all tied 4-bit candidate-gate replacements, fixed identity reset.
// Exact integer gate/state/partition; floating log rank only; full causal replay separate.
#include <bits/stdc++.h>
using namespace std;using I=int64_t;using U=uint64_t;using V=__int128_t;
static constexpr int L=-7,R=7,M=15;
struct Read{ifstream f;Read(string p):f(p,ios::binary){}template<class T>T one(){T v;f.read((char*)&v,sizeof(v));assert(f);return v;}template<class T>vector<T> many(size_t n){vector<T>v(n);f.read((char*)v.data(),sizeof(T)*n);assert(f);return v;}};
I divround(I x,I den){assert(den>0);return x>=0?(x+den/2)/den:-((-x+den/2)/den);}
int main(int argc,char**argv){assert(argc==2);auto start=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
 Read f(argv[1]);assert(f.one<uint32_t>()==0x31454e51);int T=f.one<uint32_t>(),D=f.one<uint32_t>(),K=f.one<uint32_t>();
 int se=f.one<int32_t>(),sw=f.one<int32_t>(),sb=f.one<int32_t>(),so=f.one<int32_t>(),sob=f.one<int32_t>(),sh=f.one<int32_t>(),sg=f.one<int32_t>(),za=f.one<int32_t>();
 assert(T>0&&D>0&&K>1&&sg>=1&&sg<=6&&za>=0&&za<=45);
 auto E=f.many<int8_t>((K+1)*D),W=f.many<int8_t>(D*D),B=f.many<int8_t>(D),O=f.many<int8_t>(D*K),OB=f.many<int8_t>(K);
 auto P=f.many<int8_t>((size_t)T*D),H=f.many<int8_t>((size_t)T*D),N=f.many<int8_t>((size_t)T*D);auto A=f.many<I>((size_t)T*D);auto X=f.many<uint16_t>(T),Y=f.many<uint16_t>(T);assert(f.f.peek()==EOF);
 int DG=1<<sg,G=R-L;assert(za>=1&&sh>=1&&sh<=30);I cs=I(1)<<sh,gd=I(1)<<za;
 auto shift=[](int x){assert(x>=0&&x<=45);return I(1)<<x;};
 auto mul=[&](I z){assert(V(cs)*z<LLONG_MAX/128);return cs*z;};I ec=mul(shift(za-se)),wc=mul(shift(za-sw-sh)),bc=mul(shift(za-sb));
 int os=max({0,so+sh,sob});assert(os>=1&&os<=45);I od=I(1)<<os,oc=shift(os-so-sh),obc=shift(os-sob);
 V bound=V(D)*R*R*oc+V(R)*obc;assert(bound+od<LLONG_MAX/2);
 // Choose exact unsigned partition lane by a per-row bound over ALL
 // one-coordinate replacements, not a worst-case unrelated hidden vector.
 vector<I> maxcol(K);for(int i=0;i<D;i++)for(int k=0;k<K;k++)maxcol[k]=max(maxcol[k],I(abs((int)O[(size_t)i*K+k])));
 auto gate=[&](I a){return (int)clamp(divround(a,gd),I(L),I(R))-L;};
 auto state=[&](int p,int u,int gn){return (int)clamp(divround(I(DG-u)*p+I(u)*(gn+L),DG),I(L),I(R));};
 size_t NE=E.size(),NW=W.size(),NB=B.size(),Q=NE+NW+NB;
 vector<uint32_t>order(T);iota(order.begin(),order.end(),0);auto pkey=[&](uint32_t i){return &P[(size_t)i*D];};
 sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){if(X[a]!=X[b])return X[a]<X[b];return memcmp(pkey(a),pkey(b),D)<0;});
 double sort_seconds=sec();vector<int>hist(K);U groups=0;
 vector<double>diff(Q*(M+1));vector<I>ar(K),lg(K);vector<U>pw(K);vector<double>loss(G+1);U cross=0,local_nontrivial=0,head_proposals=0;double baseloss=0;U fallback_rows=0;
 I azmax=0;for(I a:A){assert(a>LLONG_MIN/2&&a<LLONG_MAX/2);azmax=max(azmax,abs(a));}
 assert(V(cs)*V(azmax)+V(R-L)*max({V(ec),V(R)*wc,V(bc)})+gd<LLONG_MAX/2);
 for(int st=0;st<T;){int t=order[st],end=st+1;int x=X[t];assert(x<=K);auto p=&P[(size_t)t*D],h=&H[(size_t)t*D],n=&N[(size_t)t*D];auto aa=&A[(size_t)t*D];
 while(end<T&&X[order[end]]==x&&!memcmp(p,pkey(order[end]),D))end++;int mult=end-st;groups++;fill(hist.begin(),hist.end(),0);
 for(int z=st;z<end;z++){int a=order[z];assert(Y[a]<K);hist[Y[a]]++;assert(!memcmp(h,&H[(size_t)a*D],D)&&!memcmp(n,&N[(size_t)a*D],D)&&!memcmp(aa,&A[(size_t)a*D],D*sizeof(I)));}st=end;
 for(int k=0;k<K;k++)ar[k]=I(OB[k])*obc;for(int j=0;j<D;j++){assert(h[j]>=L&&h[j]<=R&&p[j]>=L&&p[j]<=R&&n[j]>=0&&n[j]<=DG);I c=I(h[j])*oc;auto row=&O[(size_t)j*K];for(int k=0;k<K;k++)ar[k]+=c*row[k];}
 I low=LLONG_MAX,high=LLONG_MIN;for(int k=0;k<K;k++){I d=I(R-L)*oc*maxcol[k];low=min(low,divround(ar[k]-d,od));high=max(high,divround(ar[k]+d,od));}
 bool fast=high-low>=0&&high-low<62&&V(K)*(U(1)<<(high-low))<LLONG_MAX;fallback_rows+=!fast;
 auto power=[&](I l){assert(fast&&l>=low&&l<=high);return U(1)<<(l-low);};
 // General stable log-sum-exp ranking if the exact machine partition lane
 // cannot fit. Integer logits remain exact; all accepted edits still require
 // the actual QRNN whole integer/rational score, independent of this rank.
 auto local_loss=[&](I c,const int8_t* row){I mx=LLONG_MIN;U z=0;long double target=0;for(int k=0;k<K;k++){I l=divround(ar[k]+(row?c*row[k]:0),od);target+=(long double)hist[k]*l;if(fast)z+=power(l);else mx=max(mx,l);}
 if(fast)return mult*log2((double)z)+double((long double)mult*low-target);long double a=0;for(int k=0;k<K;k++){I l=divround(ar[k]+(row?c*row[k]:0),od);a+=exp2l((long double)(l-mx));}return mult*double(log2l(a))+double((long double)mult*mx-target);};
 double oldloss=local_loss(0,nullptr);baseloss+=oldloss;
 for(int j=0;j<D;j++){I ga=cs*aa[j];int u0=gate(ga);assert(state(p[j],n[j],u0)==h[j]);
  if(n[j]==0)continue;
  // All final hidden values from the physical gate alphabet; compute local
  // likelihood exactly before log. Each new h shared across gate values.
  array<double,M>table{};array<bool,M>seen{};table[h[j]-L]=oldloss;seen[h[j]-L]=true;auto row=&O[(size_t)j*K];
  for(int u=0;u<=G;u++){int v=state(p[j],n[j],u),index=v-L;if(!seen[index]){I c=I(v-h[j])*oc;table[index]=local_loss(c,row);seen[index]=true;head_proposals++;}loss[u]=table[index];}
  auto add=[&](size_t ix,I c,int old){if(!c)return;assert(old>=L&&old<=R);I a0=ga+c*(c>0?L-old:R-old),a1=ga+c*(c>0?R-old:L-old);int g0=gate(a0),g1=gate(a1);if(g0==g1)return;auto d=&diff[ix*(M+1)];I s=abs(c);bool touched=false;
   for(int l=g0;l<g1;l++){double v=loss[l+1]-loss[l];if(v==0)continue;I thr=I(l+L)*gd+gd/2+(l+L<0?1:0);I a=thr-a0;assert(a>0);I k=1+(a-1)/s;assert(k>0&&k<M);if(c>0)d[k]+=v;else{d[0]+=v;d[M-k]-=v;}cross++;touched=true;}local_nontrivial+=touched;};
  add((size_t)x*D+j,ec,E[(size_t)x*D+j]);for(int i=0;i<D;i++)add(NE+(size_t)i*D+j,I(p[i])*wc,W[(size_t)i*D+j]);add(NE+NW+j,bc,B[j]);
 }
 }
 double best=0;int tensor=-1,bi=-1,bj=-1,bv=0;U menu=0;
 for(size_t x=0;x<Q;x++){int old=x<NE?E[x]:x<NE+NW?W[x-NE]:B[x-NE-NW];auto d=&diff[x*(M+1)];for(int v=1;v<M;v++)d[v]+=d[v-1];for(int v=L;v<=R;v++)if(v!=old){menu++;double g=d[old-L]-d[v-L];if(g>best){best=g;size_t id=x;int m=id<NE?2:id<NE+NW?5:8;if(m==5)id-=NE;if(m==8)id-=NE+NW;tensor=m;bi=m==8?0:id/D;bj=id%D;bv=v;}}}
 cout<<setprecision(15)<<"{\"rows\":"<<T<<",\"hidden\":"<<D<<",\"classes\":"<<K<<",\"full_menu\":"<<menu<<",\"baseline_loss_display\":"<<baseloss<<",\"tensor\":"<<tensor<<",\"i\":"<<bi<<",\"j\":"<<bj<<",\"v\":"<<bv<<",\"one_step_gain_bits\":"<<best<<",\"actual_nonzero_threshold_crossings\":"<<cross<<",\"nontrivial_event_coordinates\":"<<local_nontrivial<<",\"local_head_variants\":"<<head_proposals<<",\"range_bytes\":"<<diff.size()*sizeof(double)<<",\"fallback_groups\":"<<fallback_rows<<",\"groups\":"<<groups<<",\"sort_seconds\":"<<sort_seconds<<",\"seconds\":"<<sec()<<"}"<<endl;
}
