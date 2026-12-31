// Exact local Unicode UTF-8 validity constraint (RFC 3629).
// A format contract, not learned linguistic semantics.
#include "integer_log_bounds.h"
#define APQ_SAMPLE_NO_MAIN
#include "apq_ancestral_sample.cpp"
struct UTF8{
 int remain=0,lo=128,hi=191;
 bool allow(int y,uint64_t left=UINT64_MAX)const{
  if(remain)return left>=uint64_t(remain)&&lo<=y&&y<=hi;
  if(y<=127)return true;
  if(y>=0xc2&&y<=0xdf)return left>=2;
  if(y>=0xe0&&y<=0xef)return left>=3;
  if(y>=0xf0&&y<=0xf4)return left>=4;
  return false;
 }
 bool consume(int y){
  if(!allow(y))return false;
  if(remain){remain--;lo=128;hi=191;return true;}
  if(y<=127)return true;
  lo=128;hi=191;
  if(y<=0xdf)remain=1;
  else if(y<=0xef){remain=2;if(y==0xe0)lo=160;if(y==0xed)hi=159;}
  else{remain=3;if(y==0xf0)lo=144;if(y==0xf4)hi=143;}
  return true;
 }
 vector<int> mask(uint64_t left=UINT64_MAX)const{vector<int>A;for(int y=0;y<256;y++)if(allow(y,left))A.push_back(y);return A;}
};
Z base_mass(const Base&b,int q,const array<int,257>&pref,int h=1,int depth=0,int start=0,U p=1){
 int n=1<<(8-depth),count=pref[start+n]-pref[start];if(!count)return 0;if(count==n)return Z(p)<<(8*(8-depth));
 auto*v=b.Qv.data()+size_t(b.cls(q))*255;return base_mass(b,q,pref,2*h,depth+1,start,p*(256-v[h-1]))+base_mass(b,q,pref,2*h+1,depth+1,start+n/2,p*v[h-1]);
}
Q ppm_valid(ppm_native::PPM&m,const vector<uint8_t>&raw,const array<bool,256>&allowed){
 auto P=m.path(raw,raw.size(),false);array<bool,256>seen{};int av=256;Q pre=1,out=0;
 for(int i=(int)P.size()-1;i>=0&&av;i--){auto p=P[i];U n=0,d=0,c=0;vector<int>z;
  for(auto k=m.r[p].b;k;k=m.r[k].a)if(!seen[m.r[k].c]){n+=m.r[k].b;d++;if(allowed[m.r[k].c])c+=m.r[k].b;z.push_back(m.r[k].c);}
  if(!d)continue;U den=n+(d==(U)av?0:d);if(c)out+=pre*frac(c,den);
  for(int y:z){seen[y]=1;av--;}if(av)pre*=frac(d,den);
 }
 if(av){U n=0;for(int y=0;y<256;y++)if(!seen[y]&&allowed[y])n++;out+=pre*frac(n,av);}out.canonicalize();assert(out>=0&&out<=1);return out;
}
Q valid_mass(QDec&d,const UTF8&s){
 auto A=s.mask();array<int,257>pref{};array<bool,256>allowed{};U local=0,glob=0;
 for(int y:A){allowed[y]=true;local+=d.C[size_t(d.q)*256+y];glob+=d.Y[y];}
 for(int y=0;y<256;y++)pref[y+1]=pref[y]+allowed[y];
 Z B=base_mass(d.B,d.q,pref);Q out=0;auto*w=d.tk();
 for(int j=0;j<d.J;j++){auto&e=d.m.e[j];Q p;
  if(e.g==2)p=ppm_valid(*d.P[e.ppm],d.raw,allowed);
  else{auto a=d.coeff(e);p=Q(a.A*B+a.L*local+a.G*glob,a.D);p.canonicalize();}
  out+=p*w[j];
 }out/=256;out.canonicalize();assert(out>0&&out<1);return out;
}
int direct_conditioned(SampleDec&d,const vector<int>&A){
 vector<Co>co;vector<SparseLaw>pl;vector<int>pi(d.J,-1);Z den=1;
 for(int j=0;j<d.J;j++){auto&e=d.m.e[j];if(e.g==2){pi[j]=pl.size();pl.push_back(ppm_law(*d.P[e.ppm],d.raw));co.push_back({0,0,0,pl.back().D});}else co.push_back(d.coeff(e));den=lcmz(den,co.back().D);}
 vector<Z>z;Z total=0;auto*w=d.tk();
 for(int y:A){Z m=0;U b=d.B.num(d.q,y);for(int j=0;j<d.J;j++){Z n;if(pi[j]>=0)n=pl[pi[j]].at(y);else{auto&c=co[j];n=c.A*b+c.L*d.C[size_t(d.q)*256+y]+c.G*d.Y[y];}m+=Z(w[j])*n*(den/co[j].D);}z.push_back(m);total+=m;}
 Z x=d.rng.below(total);for(size_t i=0;i<z.size();i++){if(x<z[i])return A[i];x-=z[i];}assert(false);return 0;
}
#ifndef APQ_UTF8_NO_MAIN
int main(int argc,char**argv){
 auto t0=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};ifstream check(argv[1],ios::binary);char tag[4];check.read(tag,4);assert(string(tag,4)=="UAP1");
 bool score=string(argv[4])=="score";SampleDec d(argv[1],argv[2],score?0:stoull(argv[7]));UTF8 s;ifstream f(argv[3],ios::binary);double init=sec();
 if(score){IntegerLogBounds gain;long double display=0;size_t n=0;for(int y;(y=f.get())>=0;n++){assert(s.allow(y));Q z=valid_mass(d,s);gain.append(z.get_num(),z.get_den());display+=l2z(z.get_den())-l2z(z.get_num());d.observe(y,true);assert(s.consume(y));}
  assert(!s.remain);cout<<setprecision(15)<<"{\"bytes\":"<<n<<",\"old_bits\":"<<(double)d.bits<<",\"new_bits\":"<<(double)(d.bits-display)<<",\"gain_display_bits\":"<<(double)display<<",\"gain_lower_scaled\":\""<<IntegerLogBounds::str(gain.lo)<<"\",\"gain_upper_scaled\":\""<<IntegerLogBounds::str(gain.hi)<<"\",\"log_scale\":"<<gain.S<<",\"wrapper_bytes\":4,\"paid_cert\":"<<(gain.lo>(__int128)32*gain.S?"true":"false")<<",\"complete_sec\":"<<sec()<<"}"<<endl;return 0;
 }
 int pre=stoi(argv[4]),gen=stoi(argv[5]);for(int i=0;i<pre;i++){int y=f.get();assert(y>=0&&s.consume(y));d.observe(y);}double prefill=sec()-init,start=sec();size_t rejected=0,forced=0,draws=0;vector<uint8_t>v;
 for(int i=0;i<gen;i++){
  auto left=uint64_t(gen-i);auto A=s.mask(left);assert(!A.empty());int y=-1;
  // Work-budget measured in direct candidate/expert cells. Switching after
  // any number of failed draws preserves conditional law; not wall optimum.
  size_t cap=A.size()*d.J;
  for(size_t j=0;j<cap;j++){int z=d.draw();draws++;if(s.allow(z,left)){y=z;break;}rejected++;}
  if(y<0){y=direct_conditioned(d,A);forced++;}
  assert(s.allow(y,left)&&s.consume(y));d.observe(y);v.push_back(y);
 }
 assert(!s.remain);double gen_time=sec()-start;ofstream out(argv[6],ios::binary);out.write((char*)v.data(),v.size());cout<<setprecision(15)<<"{\"generated\":"<<gen<<",\"draws\":"<<draws<<",\"rejected\":"<<rejected<<",\"direct_fallback\":"<<forced<<",\"utf8_complete_valid\":true,\"init_sec\":"<<init<<",\"prefill_sec\":"<<prefill<<",\"gen_sec\":"<<gen_time<<",\"bytes_per_sec\":"<<gen/gen_time<<",\"complete_sec\":"<<sec()<<"}"<<endl;
}

#endif
