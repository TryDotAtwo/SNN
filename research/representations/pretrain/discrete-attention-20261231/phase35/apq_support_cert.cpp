#define APQ_SUPPORT_NO_MAIN
#include "apq_support_fit.cpp"
struct Product{vector<Z>a;vector<bool>h;void mul(Z p){if(p==1)return;size_t i=0;while(i<h.size()&&h[i]){p*=a[i];h[i]=false;i++;}if(i==h.size()){h.push_back(true);a.push_back(move(p));}else{h[i]=true;a[i]=move(p);}}Z get(){Z z=1;for(size_t i=0;i<h.size();i++)if(h[i])z*=a[i];return z;}};
int main(int argc,char**argv){
 auto t=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-t).count();};
 QDec d(argv[1],argv[2]);Model m(argv[4]);assert(m.base==d.m.base&&m.round_D==256);
 vector<Expert>E=d.m.e;vector<int> idx;
 for(auto e:m.e){auto i=find_if(E.begin(),E.end(),[&](auto a){return key(a)==key(e);});if(i==E.end()){assert(e.g!=2);idx.push_back(E.size());E.push_back(e);}else idx.push_back(i-E.begin());}
 int K=d.B.K+1;vector<uint8_t>newtickets(size_t(K)*m.e.size());
 for(int q=0;q<K;q++)for(size_t j=0;j<m.e.size();j++)newtickets[size_t(q)*m.e.size()+j]=m.e[j].k;
 Product P,Q;long double oldbits=0,newbits=0;uint64_t n=0;ifstream in(argv[3],ios::binary);
 for(int y;(y=in.get())>=0;n++){
  int q=d.q;U b=d.B.num(q,y);vector<Rat>r;
  for(auto&e:E){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*b+c.L*d.C[size_t(q)*256+y]+c.G*d.Y[y],c.D});}}
  Z D=1;for(auto&a:r)D=lcmz(D,a.d);vector<Z>nums;for(auto&a:r)nums.push_back(a.n*(D/a.d));
  auto commit=[&](uint8_t*w,const vector<int>&ii){Z sum=0;vector<Z>f;for(size_t j=0;j<ii.size();j++){f.push_back(Z(w[j])*nums[ii[j]]);sum+=f.back();}auto z=integer_project(f);for(size_t j=0;j<z.size();j++)w[j]=z[j];return sum;};
  vector<int> ii(d.J);iota(ii.begin(),ii.end(),0);Z a=commit(d.tk(),ii),b2=commit(newtickets.data()+size_t(q)*m.e.size(),idx);
  Z g;mpz_gcd(g.get_mpz_t(),a.get_mpz_t(),b2.get_mpz_t());P.mul(b2/g);Q.mul(a/g);oldbits+=l2z(D)+8-l2z(a);newbits+=l2z(D)+8-l2z(b2);
  d.advance(y);if((n&(n+1))==0)cerr<<n+1<<" "<<sec()<<endl;
 }
 Z a=P.get(),b=Q.get();int rawsign=mpz_cmp(a.get_mpz_t(),b.get_mpz_t());long long wirebits=8LL*((long long)filesystem::file_size(argv[1])-(long long)filesystem::file_size(argv[4]));if(wirebits>=0)a<<=wirebits;else b<<=-wirebits;int sign=mpz_cmp(a.get_mpz_t(),b.get_mpz_t());
 cout<<setprecision(15)<<"{\"bytes\":"<<n<<",\"old_bits\":"<<(double)oldbits<<",\"new_bits\":"<<(double)newbits<<",\"wire_gain_bits\":"<<wirebits<<",\"raw_gain_sign\":"<<rawsign<<",\"paid_gain_sign\":"<<sign<<",\"paid_gain_display\":"<<(double)(oldbits-newbits+wirebits)<<",\"numerator_bits\":"<<mpz_sizeinbase(a.get_mpz_t(),2)<<",\"denominator_bits\":"<<mpz_sizeinbase(b.get_mpz_t(),2)<<",\"seconds\":"<<sec()<<"}"<<endl;
}
