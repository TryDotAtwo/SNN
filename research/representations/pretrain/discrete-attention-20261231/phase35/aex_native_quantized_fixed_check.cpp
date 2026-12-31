#define main original_main
#include "aex_native_quantized_fixed.cpp"
#undef main
vector<int> ref(const vector<uint8_t>&w,const vector<Rat>&r){
 vector<mpq_class> f;mpq_class total=0;for(size_t j=0;j<w.size();j++){mpq_class x(Z(w[j])*r[j].n,r[j].d);x.canonicalize();f.push_back(x);total+=x;}
 vector<int> z;int sum=0;for(auto x:f){mpq_class v=x*(257-(int)w.size())/total;Z t;mpz_cdiv_q(t.get_mpz_t(),v.get_num_mpz_t(),v.get_den_mpz_t());z.push_back(t.get_ui());sum+=z.back();}
 while(sum<256){size_t j=0;for(size_t i=1;i<w.size();i++)if(z[i]*f[j]<z[j]*f[i])j=i;z[j]++;sum++;}
 return z;
}
int main(int argc,char**argv){QDec d(argv[1],argv[2]);size_t pass=0,fall=0,checks=0;
 // All possible support sizes at D=256; extreme, equal, exact-dyadic,
 // asymmetric and arbitrarily wide rational probabilities.
 for(int k=2;k<=256;k++){d.J=k;vector<uint8_t>w(k,1);w[0]+=256-k;
 for(int a=0;a<5;a++){vector<Rat> r;for(int j=0;j<k;j++){
  if(a==0)r.push_back({1,1});
  if(a==1)r.push_back({1,2});
  if(a==2)r.push_back({Z(j+1),Z(k+1)});
  if(a==3)r.push_back({1,Z(1)<<(64+j)});
  if(a==4)r.push_back({(Z(1)<<(64+j))+j,(Z(1)<<(64+j+1))+k});
 }vector<int> out;bool ok=d.fixed_project(w.data(),r,out);if(ok){assert(out==ref(w,r));pass++;}else fall++;checks++;
 }}
 cout<<"{\"support_sizes\":255,\"checks\":"<<checks<<",\"certified\":"<<pass<<",\"fallback\":"<<fall<<"}"<<endl;
}
