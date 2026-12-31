// Exact discrete all-use final-logit threshold traversal; approximate scalar
// logs rank candidates, independent integer full model cert accepts one edit.
#include <bits/stdc++.h>
using namespace std;using I=int64_t;using V=__int128_t;using U=uint64_t;
static constexpr int L=-7,R=7,M=R-L+1; // deployed QGRD four-bit alphabet
struct Read{ifstream f;Read(string p):f(p,ios::binary){}template<class T> T one(){T v;f.read((char*)&v,sizeof(v));assert(f);return v;}template<class T>vector<T> many(size_t N){vector<T>v(N);f.read((char*)v.data(),sizeof(T)*N);assert(f);return v;}};
int main(int argc,char**argv){assert(argc==2||argc==3);bool major=argc==3&&string(argv[2])=="major";assert(argc==2||major);auto start=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-start).count();};
 Read f(argv[1]);assert(f.one<uint32_t>()==0x31454851);int N=f.one<uint32_t>(),D=f.one<uint32_t>(),K=f.one<uint32_t>(),sw=f.one<int32_t>(),sb=f.one<int32_t>(),sh=f.one<int32_t>();
 assert(N>0&&D>0&&K>1);auto w=f.many<int8_t>(size_t(D)*K),b=f.many<int8_t>(K),H=f.many<int8_t>(size_t(N)*D);auto Y=f.many<uint16_t>(N);assert(f.f.peek()==EOF);
 int S=max({0,sw+sh,sb}),es=S-sw-sh,eb=S-sb;assert(S>=1&&S<=61&&es>=0&&es<=61&&eb>=0&&eb<=61);I den=I(1)<<S,Wscale=I(1)<<es,Bscale=I(1)<<eb;
 // Fail closed outside machine range; general multiprecision path follows
 // identical threshold algorithm. Bound every possible replacement, not sample.
 int hm=0;for(auto x:H)hm=max(hm,abs((int)x));for(auto x:w)assert(L<=x&&x<=R);for(auto x:b)assert(L<=x&&x<=R);
 V maximum=V(D)*hm*R*Wscale+V(R)*Bscale;
 assert(maximum+den+V(2)*(R-L)*max(V(hm)*Wscale,V(Bscale))<numeric_limits<I>::max());
 auto rnd=[&](I x){return x>=0?(x+den/2)/den:-((-x+den/2)/den);};
 // Exact complete hidden-vector signature grouping, no label in key.
 vector<uint32_t>order(N);iota(order.begin(),order.end(),0);auto key=[&](uint32_t i){return &H[(size_t)i*D];};
 sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){return memcmp(key(a),key(b),D)<0;});
 double sort_seconds=sec();vector<int>hist(K);U groups=0;long double empirical=0;
 vector<double>diff((size_t)(D+1)*K*(M+1));vector<I>A(K),logit(K),coeff(D+1);vector<double>p(K),cost;U crossing=0,changed=0;long double base_loss=0;I minlog=0,maxlog=0,max_width=0;
 for(int t=0;t<N;){int end=t+1;auto h=key(order[t]);while(end<N&&!memcmp(h,key(order[end]),D))end++;int mult=end-t;groups++;fill(hist.begin(),hist.end(),0);for(int v=t;v<end;v++){int y=Y[order[v]];assert(y<K);hist[y]++;}t=end;
  for(int n:hist)if(n)empirical+=double(n)*log2(double(mult)/n);for(int j=0;j<K;j++)A[j]=I(b[j])*Bscale;for(int i=0;i<D;i++){coeff[i]=I(h[i])*Wscale;auto row=&w[(size_t)i*K];for(int j=0;j<K;j++)A[j]+=coeff[i]*row[j];}coeff[D]=Bscale;
  I mx=LLONG_MIN;for(int j=0;j<K;j++){logit[j]=rnd(A[j]);mx=max(mx,logit[j]);minlog=min(minlog,logit[j]);maxlog=max(maxlog,logit[j]);}double z=0;for(int j=0;j<K;j++){p[j]=exp2(double(logit[j]-mx));z+=p[j];}assert(isfinite(z)&&z>0);base_loss+=mult*log2(z);for(int j=0;j<K;j++)base_loss+=double(hist[j])*(mx-logit[j]);
  // Direct common score change for a single output column, indexed by
  // every crossed integer logit boundary. Row scores are only ranking.
  for(int j=0;j<K;j++){I a=A[j],lg=logit[j];double other=z-p[j];assert(other>0);
   I cmax=max(I(hm)*Wscale,Bscale);I lo=rnd(a-I(R-L)*cmax),hi=rnd(a+I(R-L)*cmax);max_width=max(max_width,hi-lo);
   // Bound derived from actual deployment scale/activations. No candidate cap.
   cost.resize(hi-lo);for(I l=lo;l<hi;l++){double x=exp2(double(l-mx)),u=exp2(double(l+1-mx));cost[l-lo]=mult*(major?x/(z*log(2.0)):log2((other+u)/(other+x)))-hist[j];assert(isfinite(cost[l-lo]));}
   for(int i=0;i<=D;i++){I c=coeff[i];if(!c)continue;int old=i==D?b[j]:w[(size_t)i*K+j];I a0=a+c*(c>0?L-old:R-old),a1=a+c*(c>0?R-old:L-old),l0=rnd(a0),l1=rnd(a1);if(l0==l1)continue;assert(l0>=lo&&l1<=hi);changed++;
    auto d=&diff[((size_t)i*K+j)*(M+1)];I s=abs(c);
    for(I l=l0;l<l1;l++){I thr=l*den+den/2+(l<0?1:0);I u=thr-a0;assert(u>0);I k=1+(u-1)/s;assert(k>0&&k<M);
     double v=cost[l-lo];if(c>0)d[k]+=v;else{d[0]+=v;d[M-k]-=v;}crossing++;}
   }
  }
 }
 double best=0;int bi=-1,bj=-1,bv=0;U total=0;vector<double>bc(K);vector<int>ic(K,-1),vc(K);
 for(int i=0;i<=D;i++)for(int j=0;j<K;j++){auto d=&diff[((size_t)i*K+j)*(M+1)];for(int v=1;v<M;v++)d[v]+=d[v-1];int old=i==D?b[j]:w[(size_t)i*K+j];for(int v=L;v<=R;v++)if(v!=old){total++;double gain=d[old-L]-d[v-L];if(gain>best){best=gain;bi=i;bj=j;bv=v;}if(gain>bc[j]){bc[j]=gain;ic[j]=i;vc[j]=v;}}}
 cout<<setprecision(15)<<"{\"rows\":"<<N<<",\"hidden\":"<<D<<",\"classes\":"<<K<<",\"menu\":"<<total<<",\"old_loss\":"<<double(base_loss)<<",\"i\":"<<bi<<",\"j\":"<<bj<<",\"v\":"<<bv<<",\"gain_bits\":"<<best<<",\"threshold_crossings\":"<<crossing<<",\"nontrivial_event_coordinates\":"<<changed<<",\"min_logit\":"<<minlog<<",\"max_logit\":"<<maxlog<<",\"max_threshold_width\":"<<max_width<<",\"range_accumulator_bytes\":"<<diff.size()*sizeof(double)<<",\"groups\":"<<groups<<",\"sort_seconds\":"<<sort_seconds<<",\"empirical_unconstrained_head_lower_bits\":"<<double(empirical)<<",\"seconds\":"<<sec();if(major){cout<<",\"majorizer_gain_bits\":"<<accumulate(bc.begin(),bc.end(),0.)<<",\"edits\":[";bool comma=false;for(int j=0;j<K;j++)if(ic[j]>=0){if(comma)cout<<",";comma=true;cout<<"["<<ic[j]<<","<<j<<","<<vc[j]<<"]";}cout<<"]";}cout<<"}"<<endl;
}
