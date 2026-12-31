#include "apq_device_interval.h"
#define main original_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
// Actual APQ learned checkpoint, not tensor mock. Interval rank and commit
// use shared raw conditional factors, with exact original C++ fallback.
template<class F> struct FastDec:QDec{
 using I=APQI<F>;
 size_t rank_yes=0,rank_no=0,commit_yes=0,commit_no=0;
 FastDec(string cp,string abi):QDec(cp,abi){}
 struct PL{array<I,256> p;array<bool,256>seen{};I uni;};
 PL law(ppm_native::PPM&m){
  PL o;auto P=m.path(raw,raw.size(),false);int av=256;I pre=I::exact(1);
  for(int i=(int)P.size()-1;i>=0&&av;i--){
   auto p=P[i];uint64_t n=0,d=0;vector<pair<int,uint32_t>>z;
   for(auto k=m.r[p].b;k;k=m.r[k].a)if(!o.seen[m.r[k].c]){n+=m.r[k].b;d++;z.push_back({m.r[k].c,m.r[k].b});}
   if(!d)continue;I den=I::integer(n+(d==av?0:d));for(auto [y,c]:z){o.seen[y]=true;av--;o.p[y]=pre*I::integer(c)/den;}
   pre=pre*I::integer(d)/den;
  }
  o.uni=av?pre/I::integer(av):I::exact(0);return o;
 }
 struct Coeff{I A,L,G;};
 Coeff co(const Expert&e){
  I A=I::dyadic(e.a),G=e.g==1?I::dyadic(e.b):I::exact(0);
  I D=A+I::integer(N[q])+G*I::integer(raw.size());
  return {A/D,I::exact(1)/D,G/D};
 }
 static I at(const PL&p,int y){return p.seen[y]?p.p[y]:p.uni;}
 int fast_step(){
  auto*w=tk();I A=I::exact(0),L=A,G=A;
  vector<Coeff>c;vector<PL>p;vector<int>pi(J,-1);c.resize(J);
  for(int j=0;j<J;j++){auto&e=m.e[j];if(e.g==2){pi[j]=p.size();p.push_back(law(*P[e.ppm]));}
   else{c[j]=co(e);I W=I::integer(w[j]);A=A+W*c[j].A;L=L+W*c[j].L;G=G+W*c[j].G;}}
  if(!A.good()||!L.good()||!G.good()){rank_no++;return QDec::step();}
  array<bool,256>S{};for(int y=0;y<256;y++){if((L.hi>0&&this->C[(size_t)q*256+y])||(G.hi>0&&Y[y]))S[y]=true;for(auto&l:p)if(l.seen[y])S[y]=true;}
  if(A.hi>0){auto o=B.rank(q);for(int j=0;j<256;j++)if(!S[o[j]]){S[o[j]]=true;break;}}else{for(int j=0;j<256;j++)if(!S[j]){S[j]=true;break;}}
  array<I,256>scores;
  for(int y=0;y<256;y++)if(S[y]){
   candidate_cells++;I b=I::integer(B.num(q,y))*I::dyadic(-64);
   I v=A*b+L*I::integer(this->C[(size_t)q*256+y])+G*I::integer(Y[y]);
   for(int j=0;j<J;j++)if(pi[j]>=0)v=v+I::integer(w[j])*at(p[pi[j]],y);
   scores[y]=v;
  }
  int y=apq_rank(scores.data(),S.data(),256);if(y<0){rank_no++;return QDec::step();}
  rank_yes++;
  vector<I>mass(J);I b=I::integer(B.num(q,y))*I::dyadic(-64);
  for(int j=0;j<J;j++){I prob=pi[j]>=0?at(p[pi[j]],y):(c[j].A*b+c[j].L*I::integer(this->C[(size_t)q*256+y])+c[j].G*I::integer(Y[y]));mass[j]=I::integer(w[j])*prob;}
  vector<int>z(J);if(apq_project(mass.data(),J,256,z.data())){for(int j=0;j<J;j++)w[j]=z[j];commit_yes++;updates++;advance(y);}
  else{commit_no++;QDec::observe(y);}
  return y;
 }
};
template<class F> int run(int argc,char**argv){
 FastDec<F>d(argv[1],argv[2]);ifstream f(argv[3],ios::binary);int pre=stoi(argv[4]),g=stoi(argv[5]);
 for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);d.observe(y);}
 bool control=argc>8;unique_ptr<QDec>ref;
 if(control){ref=make_unique<QDec>(argv[1],argv[2]);ifstream a(argv[3],ios::binary);for(int i=0;i<pre;i++)ref->observe(a.get());}
 auto t=chrono::steady_clock::now();vector<uint8_t>bytes;
 for(int i=0;i<g;i++){int y=d.fast_step();bytes.push_back(y);if(control){assert(y==ref->step());assert(d.tickets==ref->tickets);}}
 double sec=chrono::duration<double>(chrono::steady_clock::now()-t).count();ofstream o(argv[6],ios::binary);o.write((char*)bytes.data(),bytes.size());cout<<setprecision(15)<<"{\"precision\":"<<numeric_limits<F>::digits<<",\"gen_bytes\":"<<g<<",\"gen_seconds\":"<<sec<<",\"bytes_per_sec\":"<<g/sec<<",\"rank_yes\":"<<d.rank_yes<<",\"rank_no\":"<<d.rank_no<<",\"commit_yes\":"<<d.commit_yes<<",\"commit_no\":"<<d.commit_no<<",\"all_tickets_checked\":"<<(control?"true":"false")<<"}"<<endl;return 0;
}
int main(int argc,char**argv){assert(argc>=8);return string(argv[7])=="float"?run<float>(argc,argv):run<double>(argc,argv);}
