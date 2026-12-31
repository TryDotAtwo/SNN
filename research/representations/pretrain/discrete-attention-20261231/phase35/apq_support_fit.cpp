// Actual deployed APQ law, shared exogenous provider emissions, all legal
// single support deletions, replacements and minimal births in supplied universe.
// Positive dyadic enclosures certify exact ticket state; exact GMP fallback.
#include "apq_device_interval.h"
#define main old_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
using I=APQI<double>;using T=vector<uint8_t>;
struct Alt{string edit;vector<int>idx;T prior,tickets;int wire;long double bits=0;uint64_t fast=0,slow=0,checks=0;};
using Key=tuple<int,int,int,uint32_t>;
Key key(Expert e){return {e.a,e.g,e.b,e.slots};}
static vector<int> integer_project(const vector<Z>&f){
 int J=f.size(),base=257-J,sum=0;Z all=0;for(auto&z:f)all+=z;vector<int> out(J);
 for(int j=0;j<J;j++){Z a=f[j]*base,x;mpz_cdiv_q(x.get_mpz_t(),a.get_mpz_t(),all.get_mpz_t());out[j]=x.get_ui();sum+=out[j];}
 assert(sum<=256);
 while(sum<256){int j=0;for(int i=1;i<J;i++)if(Z(out[i])*f[j]<Z(out[j])*f[i])j=i;out[j]++;sum++;}
 return out;
}
int repr_price(const vector<Expert>&e,const vector<int>&idx){int s=8;for(auto j:idx)s+=5+(e[j].g==1?2:e[j].g==2?4:0);return s;}
I ppm_interval(ppm_native::PPM&m,const vector<uint8_t>&raw,int y){
 auto p=m.path(raw,raw.size(),false);bool seen[256]{};int av=256;I w=I::exact(1);
 for(int i=(int)p.size()-1;i>=0;i--){auto u=p[i];uint64_t n=0,d=0,c=0;
  for(auto k=m.r[u].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){n+=m.r[k].b;d++;if(m.r[k].c==(uint32_t)y)c=m.r[k].b;}
  if(!d)continue;I den=I::integer(n+(d==(uint64_t)av?0:d));
  if(c)return w*I::integer(c)/den;
  assert(d<(uint64_t)av);w=w*I::integer(d)/den;
  for(auto k=m.r[u].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){seen[m.r[k].c]=1;av--;}
 }
 assert(av>0&&!seen[y]);return w/I::integer(av);
}
struct Bounds{U lo,hi;};
constexpr int bitscale=std::numeric_limits<U>::digits-1-std::bit_width(255u);
Bounds fixed(I p){assert(p.good());double a=ldexp(min(1.,p.lo),bitscale),b=ldexp(min(1.,p.hi),bitscale);return {U(floor(a)),U(ceil(b))};}
bool project(const vector<Bounds>&p,const vector<int>&idx,const uint8_t*w,vector<int>&z,U&sumlo,U&sumhi){
 int J=idx.size();U lo[256],hi[256];sumlo=sumhi=0;
 for(int j=0;j<J;j++){lo[j]=p[idx[j]].lo*w[j];hi[j]=p[idx[j]].hi*w[j];sumlo+=lo[j];sumhi+=hi[j];}
 if(!sumlo)return false;
 int base=257-J,sum=0;auto ceildiv=[](V128 a,U b){return (a+b-1)/b;};
 z.resize(J);
 for(int j=0;j<J;j++){auto a=ceildiv(V128(base)*lo[j],sumhi),b=ceildiv(V128(base)*hi[j],sumlo);if(a!=b||!a||a>=256)return false;z[j]=int(a);sum+=z[j];}
 if(sum>256)return false;
 while(sum<256){int best=0;for(int j=1;j<J;j++){auto a0=V128(z[j])*lo[best],a1=V128(z[j])*hi[best],b0=V128(z[best])*lo[j],b1=V128(z[best])*hi[j];if(a1<b0)best=j;else if(a0>=b1){}else return false;}z[best]++;sum++;}
 return true;
}
#ifndef APQ_SUPPORT_NO_MAIN
int main(int argc,char**argv){
 auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};
 QDec d(argv[1],argv[2]);Model offered(argv[4]);assert(d.m.base==offered.base);
 vector<Expert>E=d.m.e;for(auto e:offered.e)if(find_if(E.begin(),E.end(),[&](auto x){return key(x)==key(e);})==E.end()){assert(e.g!=2);E.push_back(e);}
 int J=d.J,K=d.B.K+1;vector<int>i0(J);iota(i0.begin(),i0.end(),0);T w0;for(auto&e:d.m.e)w0.push_back(e.k);
 vector<Alt>A;auto make=[&](string name,vector<int> i,T w){
  assert(i.size()==w.size()&&i.size()>=2&&i.size()<=256&&accumulate(w.begin(),w.end(),0)==256);Alt z;z.edit=name;z.idx=i;z.prior=w;z.wire=repr_price(E,i);z.tickets.resize(size_t(K)*i.size());for(int q=0;q<K;q++)copy(w.begin(),w.end(),z.tickets.begin()+size_t(q)*i.size());A.push_back(move(z));};
 make("unchanged",i0,w0);
 for(int j=0;j<J;j++)if(J>2){auto idx=i0;idx.erase(idx.begin()+j);vector<Z>f;for(auto x:idx)f.emplace_back(w0[x]);auto zz=integer_project(f);T w;for(auto x:zz)w.push_back(x);make("delete:"+to_string(j),idx,w);}
 for(int k=J;k<(int)E.size();k++){
  for(int j=0;j<J;j++){auto idx=i0;idx[j]=k;make("replace:"+to_string(j)+":"+to_string(k),idx,w0);}
  for(int j=0;j<J;j++)if(w0[j]>1){auto idx=i0;idx.push_back(k);auto w=w0;w[j]--;w.push_back(1);make("birth:"+to_string(k)+":donor:"+to_string(j),idx,w);}
 }
 uint64_t n=0,cert=0,exact=0;ifstream in(argv[3],ios::binary);
 for(int y;(y=in.get())>=0;n++){
  int q=d.q;U rawb=d.B.num(q,y);I base=I::integer(rawb)*I::dyadic(-64);
  if(n>=uint64_t(UINT32_MAX)-256&&d.m.e.end()!=find_if(d.m.e.begin(),d.m.e.end(),[](auto e){return e.g==2;}))throw overflow_error("PPM horizon requires wide backend");
  vector<Bounds>P;P.reserve(E.size());vector<bool>valid;
  for(auto e:E){I p;if(e.g==2)p=ppm_interval(*d.P[e.ppm],d.raw,y);
   else{I a=I::dyadic(e.a),b=e.g==1?I::dyadic(e.b):I::exact(0),den=a+I::integer(d.N[q])+b*I::integer(d.raw.size());p=(a*base+I::integer(d.C[size_t(q)*256+y])+b*I::integer(d.Y[y]))/den;}
   valid.push_back(p.good());P.push_back(p.good()?fixed(p):Bounds{0,U(1)<<bitscale});}
  vector<Z>num;Z denominator=1;
  auto exact_factors=[&](){if(!num.empty())return;vector<Rat>r;for(auto&e:E){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*rawb+c.L*d.C[size_t(q)*256+y]+c.G*d.Y[y],c.D});}}
   for(auto&rj:r)denominator=lcmz(denominator,rj.d);for(auto&rj:r)num.push_back(rj.n*(denominator/rj.d));};
  for(auto&a:A){auto*w=a.tickets.data()+size_t(q)*a.idx.size();vector<int>z;U l,h;bool ordinary=all_of(a.idx.begin(),a.idx.end(),[&](int j){return valid[j];});bool ok=ordinary&&project(P,a.idx,w,z,l,h);if(ok){a.fast++;cert++;}else{a.slow++;exact++;}
   double exact_bits=0; if(!ok||n<256){exact_factors();vector<Z>f;for(size_t j=0;j<a.idx.size();j++)f.push_back(Z(w[j])*num[a.idx[j]]);Z total=0;for(auto&v:f)total+=v;exact_bits=l2z(denominator)+8-l2z(total);auto ref=integer_project(f);if(ok){assert(z==ref);a.checks++;}else z=move(ref);}
   // Displays only. Every ticket transition exact. Acceptance by independent
   // whole-stream exact likelihood comparison with actual wire; not this rank.
   if(!ok)a.bits+=exact_bits;else{assert(h>0);a.bits+=bitscale+8-log2((double(l)+double(h))*0.5);}
   for(size_t j=0;j<z.size();j++)w[j]=z[j];
  }
  d.advance(y);if((n&(n+1))==0)cerr<<"progress "<<n+1<<" "<<sec()<<" "<<cert<<" "<<exact<<endl;
 }
 cout<<setprecision(15)<<"{\"bytes\":"<<n<<",\"universe\":[";
 for(size_t i=0;i<E.size();i++){if(i)cout<<",";auto e=E[i];cout<<"["<<e.a<<","<<e.g<<","<<e.b<<","<<e.slots<<"]";}cout<<"],\"seconds\":"<<sec()<<",\"candidates\":[";
 for(size_t i=0;i<A.size();i++){auto&a=A[i];if(i)cout<<",";size_t ppm_live=0;for(auto j:a.idx)if(E[j].g==2)ppm_live+=size_t(E[j].slots)*12;
  cout<<"{\"edit\":\""<<a.edit<<"\",\"wire\":"<<a.wire<<",\"posterior_bytes\":"<<a.tickets.size()<<",\"ppm_capacity_bytes\":"<<ppm_live<<",\"bits_display\":"<<(double)a.bits<<",\"priced_gain_display\":"<<(double)(A[0].bits-a.bits+8*(A[0].wire-a.wire))<<",\"certified_updates\":"<<a.fast<<",\"fallback_updates\":"<<a.slow<<",\"reference_checks\":"<<a.checks<<",\"idx\":[";
  for(size_t j=0;j<a.idx.size();j++){if(j)cout<<",";cout<<a.idx[j];}cout<<"],\"prior\":[";for(size_t j=0;j<a.prior.size();j++){if(j)cout<<",";cout<<(unsigned)a.prior[j];}cout<<"]}";}
 cout<<"]}"<<endl;
}

#endif
