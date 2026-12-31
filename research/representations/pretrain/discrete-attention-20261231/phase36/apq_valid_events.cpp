// Exact causal baseline compiler for native-token marginal likelihood.
// Binary probabilities are outward rational bounds; no target-dependent
// provider/grammar state. No raw event payload is intended for publication.
#define APQ_UTF8_NO_MAIN
#include "apq_utf8.cpp"
int main(int argc,char**argv){
 auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};
 SampleDec d(argv[1],argv[2],0);ifstream f(argv[3],ios::binary);uint64_t T=filesystem::file_size(argv[3]);ofstream out(argv[4],ios::binary);out.write((char*)&T,8);UTF8 s;U n=0;__int128 gainlb=0;long double base_loss=0;
 for(int y;(y=f.get())>=0;n++){
  assert(s.allow(y));uint32_t q=d.q;uint8_t boundary=!s.remain;Q z=valid_mass(d,s);U b=d.B.num(q,y);vector<Rat>r;Z den=1;
  for(auto&e:d.m.e){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*b+c.L*d.C[size_t(q)*256+y]+c.G*d.Y[y],c.D});}den=lcmz(den,r.back().d);}
  Z num=0;auto*w=d.tk();for(size_t j=0;j<r.size();j++)num+=Z(w[j])*r[j].n*(den/r[j].d);
  Q p(num,den*256);p.canonicalize();p/=z;p.canonicalize();assert(p>0&&p<=1);
  double lo=p.get_d(),hi=nextafter(lo,numeric_limits<double>::infinity());
  Q qlo(lo),qhi(hi);assert(qlo<=p&&p<=qhi);base_loss+=-log2((lo+hi)*.5);
  out.write((char*)&q,4);out.write((char*)&boundary,1);out.write((char*)&lo,8);out.write((char*)&hi,8);
  // -log2(z) >= 1-z, with floor directed each event.
  Z a=(z.get_den()-z.get_num())<<32,b0;mpz_fdiv_q(b0.get_mpz_t(),a.get_mpz_t(),z.get_den_mpz_t());gainlb+=b0.get_ui();
  d.qcommit(y,r,false);assert(s.consume(y));
 }
 assert(n==T&&!s.remain);out.close();cout<<setprecision(15)<<"{\"bytes\":"<<n<<",\"valid_probability_enclosure_checks\":"<<n<<",\"base_valid_bits_display\":"<<(double)base_loss<<",\"invalid_mass_gain_lower_scaled\":\""<<IntegerLogBounds::str(gainlb)<<"\",\"scale\":4294967296,\"utf8_paid_cert\":"<<(gainlb>(__int128)32*(U(1)<<32)?"true":"false")<<",\"fixed_accept\":"<<d.fixed_accept<<",\"fixed_fallback\":"<<d.fixed_fallback<<",\"seconds\":"<<sec()<<"}"<<endl;return 0;
}
