#include "apq_device_state.h"
#define main old_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
template<class F,class Count> void test(string cp,string abi,string prompt,int pre,int g,string out){
 QDec ref(cp,abi);auto&b=ref.B;vector<APQExpertD>eg;for(auto&e:ref.m.e)eg.push_back({e.a,e.g,e.b,e.ppm,(uint16_t)e.k});
 APQModelD m{(uint32_t)b.K,(uint32_t)b.M,(uint32_t)b.root,(uint32_t)eg.size(),(uint32_t)ref.P.size(),b.w==2?b.g16.data():nullptr,b.w==4?b.g32.data():nullptr,b.o.data(),b.Qv.data(),eg.data()};
 vector<Count>n(b.K+1),c((b.K+1)*256),global(256);vector<uint8_t>tickets(ref.tickets),tape(pre+g);vector<vector<APQRec>>arena(m.P);vector<APQPpmD>ppm(m.P);uint32_t path_cap=1;
 for(size_t j=0;j<m.P;j++){auto&p=*ref.P[j];arena[j].resize(p.r.size());ppm[j]={arena[j].data(),2,(uint32_t)p.r.size(),p.D,0};path_cap=max(path_cap,uint32_t(p.D+1));}
 vector<APQCoefD<F>>coef(m.J);vector<APQI<F>>pl(m.P*256),score(256),mass(m.J);vector<uint32_t>path(path_cap);bool seen[256];vector<int>proj(m.J);
 APQSeqD<F,Count>s{};s.q=m.K;s.cap=s.goal=tape.size();s.n=n.data();s.c=c.data();s.global=global.data();s.tickets=tickets.data();s.tape=tape.data();s.ppm=ppm.data();s.coef=coef.data();s.ppm_law=pl.data();s.scores=score.data();s.masses=mass.data();s.path=path.data();s.path_cap=path_cap;s.seen=seen;s.projected=proj.data();
 ifstream f(prompt,ios::binary);size_t forced=0,rank_fallback=0,post_fallback=0;auto before=chrono::steady_clock::now();
 for(int k=0;k<pre+g;k++){
  assert(s.status==0);int q=s.q,y;
  if(k<pre){y=f.get();assert(y>=0);ref.observe(y);if(s.prepare(m))s.posterior(m,y);}
  else{
   y=ref.step();
   if(s.prepare(m)){for(int j=0;j<256;j++)s.scores[j]=s.score(m,j);int a=s.rank();
    if(a<0){s.status=1;s.rank_fail++;}else{assert(a==y);s.fast_rank++;s.posterior(m,a);}
   }
  }
  if(s.status==1||s.status==2){if(s.status==1)rank_fallback++;else post_fallback++;assert(!s.fallback(m,s.len+1,y,ref.tickets.data()+size_t(q)*m.J));assert(s.fallback(m,s.len,y,ref.tickets.data()+size_t(q)*m.J));forced++;}
  assert(s.q==ref.q&&s.len==ref.raw.size()&&s.len==uint64_t(k+1)&&tape[k]==y&&tickets==ref.tickets);
 }
 assert(s.status==4&&!s.resource(m));for(size_t j=0;j<n.size();j++)assert(n[j]==ref.N[j]);for(size_t j=0;j<c.size();j++)assert(c[j]==ref.C[j]);for(size_t j=0;j<global.size();j++)assert(global[j]==ref.Y[j]);
 size_t used=0;for(size_t j=0;j<m.P;j++){auto&p=*ref.P[j];assert(ppm[j].used==p.used&&ppm[j].dropped==p.dropped);for(size_t k=0;k<p.used;k++){auto a=p.r[k];auto x=arena[j][k];assert(a.a==x.a&&a.b==x.b&&a.c==x.c);}used+=p.used*12;}
 double sec=chrono::duration<double>(chrono::steady_clock::now()-before).count();ofstream z(out,ios::binary);z.write((char*)tape.data()+pre,g);
 cout<<"{\"precision\":"<<numeric_limits<F>::digits<<",\"count_bytes\":"<<sizeof(Count)<<",\"prefill\":"<<pre<<",\"generated\":"<<g<<",\"complete_state_every_step\":true,\"arena_records_final_exact\":true,\"rank_cert\":"<<s.fast_rank<<",\"posterior_cert\":"<<s.fast_commit<<",\"rank_fallback\":"<<rank_fallback<<",\"posterior_fallback\":"<<post_fallback<<",\"forced\":"<<forced<<",\"arena_used_bytes\":"<<used<<",\"seconds_with_exact_oracle\":"<<sec<<"}"<<endl;
}
int main(int argc,char**argv){assert(argc==8);if(string(argv[7])=="float")test<float,uint32_t>(argv[1],argv[2],argv[3],stoi(argv[4]),stoi(argv[5]),argv[6]);else test<double,uint64_t>(argv[1],argv[2],argv[3],stoi(argv[4]),stoi(argv[5]),argv[6]);}
