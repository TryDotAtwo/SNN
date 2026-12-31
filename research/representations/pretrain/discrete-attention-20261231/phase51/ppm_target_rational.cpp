#define main previous_ppm_main
#include "ppm_control.cpp"
#undef main
#include <gmpxx.h>
int main(int argc,char**argv){
 if(argc<4)return 2;ifstream f(argv[1],ios::binary);vector<uint8_t>v((istreambuf_iterator<char>(f)),{});int D=stoi(argv[2]);size_t cap=stoull(argv[3]);PPM M(cap,D);
 for(size_t t=0;t<v.size();++t){
  auto P=M.path(v,t,false);array<bool,256>excluded{};int av=256;mpz_class n=1,d=1;bool done=false;
  for(int i=(int)P.size()-1;i>=0&&!done;--i){U p=P[i],nn=0,dd=0,c=0;
   for(U k=M.r[p].b;k;k=M.r[k].a)if(!excluded[M.r[k].c]){nn+=M.r[k].b;dd++;if(M.r[k].c==v[t])c=M.r[k].b;}
   if(!dd)continue;if(c){n*=c;d*=nn+(dd==av?0:dd);done=true;break;}
   assert(dd<(unsigned)av);n*=dd;d*=nn+dd;for(U k=M.r[p].b;k;k=M.r[k].a)if(!excluded[M.r[k].c]){excluded[M.r[k].c]=true;av--;}
  }
  if(!done){assert(av>0&&!excluded[v[t]]);d*=av;}mpz_class g;mpz_gcd(g.get_mpz_t(),n.get_mpz_t(),d.get_mpz_t());cout<<n/g<<" "<<d/g<<"\n";
  M.observe(v,t);
 }
}
