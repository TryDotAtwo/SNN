// Exact ancestral sampling of the actual rounded mixture law.
// No 256-way softmax/dense CDF needed: sample expert, then native component.
// All expert states update on the emitted raw byte, regardless of sampled path.
#define main old_main
#include "aex_native_quantized_fixed.cpp"
#undef main
struct RNG{
 mt19937_64 r;
 RNG(uint64_t seed):r(seed){}
 U below(U n){assert(n);int b=std::bit_width(n-1);if(!b)return 0;U m=b==64?~U(0):(U(1)<<b)-1;while(true){U z=r()&m;if(z<n)return z;}}
 Z below(const Z&n){assert(n>0);if(mpz_fits_ulong_p(n.get_mpz_t()))return Z(below(n.get_ui()));Z lim=n-1;size_t b=mpz_sizeinbase(lim.get_mpz_t(),2);size_t words=(b+63)/64;vector<U>v(words);while(true){for(auto&x:v)x=r();if(b%64)v.back()&=(U(1)<<(b%64))-1;Z z;mpz_import(z.get_mpz_t(),v.size(),-1,sizeof(U),0,0,v.data());if(z<n)return z;}}
};
struct SampleDec:QDec{
 RNG rng;vector<uint64_t>provider;uint64_t base_choices=0,local_choices=0,global_choices=0,ppm_escape=0;
 SampleDec(string cp,string abi,uint64_t seed):QDec(cp,abi),rng(seed),provider(J){}
 int count_sample(const U*c,U total){U z=rng.below(total);for(int y=0;y<256;y++){if(z<c[y])return y;z-=c[y];}assert(false);return 0;}
 int base_sample(){
  auto*v=B.Qv.data()+size_t(B.cls(q))*255;int h=1,y=0;
  for(int i=0;i<8;i++){int b=rng.below(U(256))<v[h-1];y=(y<<1)|b;h=2*h+b;}
  return y;
 }
 int ppm_sample(ppm_native::PPM&p){
  auto P0=p.path(raw,raw.size(),false);bool excluded[256]{};int av=256;
  for(int i=(int)P0.size()-1;i>=0;i--){auto s=P0[i];U n=0,d=0;
   for(auto k=p.r[s].b;k;k=p.r[k].a)if(!excluded[p.r[k].c]){n+=p.r[k].b;d++;}
   if(!d)continue;U den=n+(d==(U)av?0:d),z=rng.below(den);
   if(z<n){for(auto k=p.r[s].b;k;k=p.r[k].a)if(!excluded[p.r[k].c]){if(z<p.r[k].b)return p.r[k].c;z-=p.r[k].b;}assert(false);}
   assert(d<(U)av);ppm_escape++;
   for(auto k=p.r[s].b;k;k=p.r[k].a)if(!excluded[p.r[k].c]){excluded[p.r[k].c]=true;av--;}
  }
  assert(av>0);U z=rng.below(U(av));for(int y=0;y<256;y++)if(!excluded[y]){if(!z)return y;z--;}assert(false);return 0;
 }
 int draw(){
  auto*w=tk();U z=rng.below(U(256));int j=0;while(z>=w[j]){z-=w[j];j++;}assert(j<J);provider[j]++;auto&e=m.e[j];int y;
  if(e.g==2)y=ppm_sample(*P[e.ppm]);
  else{int s=max(0,-e.a);if(e.g==1)s=max(s,-e.b);Z A=Z(1)<<(e.a+s),L=Z(N[q])<<s,G=e.g==1?Z(raw.size())<<(e.b+s):Z(0);Z D=A+L+G,z=rng.below(D);
   if(z<A){base_choices++;y=base_sample();}
   else if(z-A<L){local_choices++;y=count_sample(C.data()+size_t(q)*256,N[q]);}
   else{global_choices++;y=count_sample(Y.data(),raw.size());}
  }
  return y;
 }
 int sample(){int y=draw();observe(y);return y;}
};
// Independent exact whole-law state update control on actual emitted path.
void exact_observe(QDec&d,int y){U b=d.B.num(d.q,y);vector<Rat>r;for(auto&e:d.m.e){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*b+c.L*d.C[size_t(d.q)*256+y]+c.G*d.Y[y],c.D});}}d.exact_qcommit(y,r,false);}
#ifndef APQ_SAMPLE_NO_MAIN
int main(int argc,char**argv){
 assert(argc>=8);auto t0=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};SampleDec d(argv[1],argv[2],stoull(argv[7]));double init=sec();int pre=stoi(argv[4]),gen=stoi(argv[5]);ifstream f(argv[3],ios::binary);vector<uint8_t>prompt;for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);prompt.push_back(y);d.observe(y);}
 double prefill=sec()-init;bool control=argc>8;unique_ptr<QDec>ref;if(control){ref=make_unique<QDec>(argv[1],argv[2]);for(int y:prompt)exact_observe(*ref,y);assert(d.tickets==ref->tickets);}
 double start=sec();vector<uint8_t>v;
 for(int i=0;i<gen;i++){int y=d.sample();v.push_back(y);if(control){exact_observe(*ref,y);assert(ref->tickets==d.tickets&&ref->q==d.q);}}
 double loop=sec()-start;ofstream o(argv[6],ios::binary);o.write((char*)v.data(),v.size());size_t pu=0,pa=0;for(auto&p:d.P){pu+=p->used*12;pa+=p->r.size()*12;}
 struct rusage r;getrusage(RUSAGE_SELF,&r);
 cout<<setprecision(15)<<"{\"seed\":"<<stoull(argv[7])<<",\"prefill\":"<<pre<<",\"generated\":"<<gen<<",\"init_sec\":"<<init<<",\"prefill_sec\":"<<prefill<<",\"gen_sec\":"<<loop<<",\"complete_sec\":"<<sec()<<",\"bytes_per_sec\":"<<gen/loop<<",\"all_tickets_checked\":"<<(control?"true":"false")<<",\"base_choices\":"<<d.base_choices<<",\"local_choices\":"<<d.local_choices<<",\"global_choices\":"<<d.global_choices<<",\"ppm_escapes\":"<<d.ppm_escape<<",\"fixed_accept\":"<<d.fixed_accept<<",\"fixed_fallback\":"<<d.fixed_fallback<<",\"ppm_used_bytes\":"<<pu<<",\"ppm_cap_bytes\":"<<pa<<",\"rss_kib\":"<<r.ru_maxrss<<",\"provider_choices\":[";
 for(size_t j=0;j<d.provider.size();j++){if(j)cout<<",";cout<<d.provider[j];}cout<<"]}"<<endl;return 0;
}

#endif
