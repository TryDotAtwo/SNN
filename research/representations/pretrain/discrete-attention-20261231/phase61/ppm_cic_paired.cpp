// Paired actual online full-byte-law benchmark, frozen identical AIPC.
// Prospective fixed resource-prefix policy; no answer/model selection.
#define PPM_CIC_NO_MAIN
#include "ppm_cic_online.cpp"
#undef PPM_CIC_NO_MAIN
#define UI OPENSSL_UI_TYPE
#include <openssl/evp.h>
#undef UI
#include <iomanip>
#include <sstream>
static bool sameS(S a,S b){return a.m==b.m&&a.e==b.e;}
static bool sameR(R a,R b){return sameS(a.lo,b.lo)&&sameS(a.hi,b.hi);}
struct FullStep{std::array<R,256> law;R observed;};
static FullStep full_step(PObserver&O,unsigned c){
 // Full raw next law is computed at pre-byte state. The known
 // observation c only selects the update from the same exact source
 // CF arrays; no full law skipped or target-selected candidate.
 if(c>=256||O.open)throw std::invalid_argument("raw observation");O.S.prepare();
 auto z=O.S.base_vec();R lit=O.literal_mass();for(auto&v:z)v=times(v,lit);
 R a=z[c];std::fill(O.Qp.begin(),O.Qp.end(),R{});U active=0;
 O.each([&](U i,R v){
  auto C=O.S.all(i);
  for(unsigned b=0;b<256;b++)if(C[b].total)z[b]=plus(z[b],scaleR(v,C[b].total));
  const CF x=C[c];if(x.count)a=plus(a,scaleR(v,x.count));
  if(x.total>x.count){if(i+1>=O.L)throw std::runtime_error("pending cap");O.Qp[i+1]=v;active++;}
 });
 R t=z[c];for(auto&v:z)v=probRatio(v,O.T);R p=z[c];
 // All probabilities computed before the causal state consumes c.
 O.A=a;O.T=t;O.P.swap(O.Qp);O.S.append(c);O.peak_active=std::max(O.peak_active,active);O.queries++;
 return {z,p};
}
struct Hash {
 EVP_MD_CTX *p=EVP_MD_CTX_new();Hash(){if(!p||EVP_DigestInit_ex(p,EVP_sha256(),nullptr)!=1)throw std::runtime_error("SHA init");}
 ~Hash(){EVP_MD_CTX_free(p);}
 void add(const void*x,size_t n){if(EVP_DigestUpdate(p,x,n)!=1)throw std::runtime_error("SHA update");}
 std::string finish(){unsigned char d[32];unsigned n=0;if(EVP_DigestFinal_ex(p,d,&n)!=1||n!=32)throw std::runtime_error("SHA final");
  std::ostringstream s;s<<std::hex<<std::setfill('0');for(unsigned char c:d)s<<std::setw(2)<<unsigned(c);return s.str();}
};
static U memavail(){
 std::ifstream f("/proc/meminfo");std::string key,unit;U n;
 while(f>>key>>n>>unit){
  if(key=="MemAvailable:")return n;
 }throw std::runtime_error("MemAvailable");
}
static W named_bound(const Param&B,U H){
 // Conservative named capacity forecast for both independent copy
 // tries, one transient reserve old capacity, two delta rings with
 // <2x aggregate capacity each, split lazy arena old+new reserve,
 // full-byte scratch and input/hash buffers. Not hard allocator RSS.
 U K=std::min(B.K,H),R=ring_bound(K);W n=W(1)+intervals(H,B.K),term=W(K)*(K+1)/2+2*W(K);
 return 3*n*sizeof(SharedNode)+4*W(R)*sizeof(Delta)+3*term*sizeof(Delta)+6*W(K)*sizeof(UI)
   +2*W(B.arena/sizeof(PRec))*sizeof(PRec)+4*(W(K)+1)*sizeof(::R)+4*W(256)*sizeof(::R)+W(65536)+B.wire.size()+4*W(B.D)+4096;
}
static U horizon_bound(const Param&B,U N,U memKiB){
 if(B.D+1>B.K)throw std::invalid_argument("paired equal COPY topology requires D+1<=K");
 U l=0,h=std::min<U>(N,UINT32_MAX);while(l<h){U m=l+(h-l+1)/2;W nodes=W(1)+intervals(m,B.K);
  if(nodes<=UINT32_MAX&&named_bound(B,m)<=W(memKiB)*1024)l=m;else h=m-1;}
 return l;
}
static void check_control(const Param&B){
 U H=B.K+3,K=std::min(B.K,H),cap=checked(W(1)+intervals(H,B.K)),ring=ring_bound(K),pb=checked((W(K)+1)*2*sizeof(R));
 PObserver a(B,H,cap,ring,false,0,H,pb),b(B,H,cap,ring,false,0,H,pb);U checks=0;
 for(U i=0;i<H;i++){
  unsigned c=unsigned((i<B.K?i:i-B.K)%256);auto w=b.weights();std::array<R,256>q;for(unsigned y=0;y<256;y++)q[y]=probRatio(w[y],b.T);
  auto z=full_step(a,c);R p=b.observe(c);
  for(unsigned y=0;y<256;y++){if(!sameR(z.law[y],q[y]))throw std::runtime_error("fused law");checks++;}
  if(!sameR(z.observed,p)||!sameR(a.A,b.A)||!sameR(a.T,b.T)||a.S.used()!=b.S.used()||a.S.dropped()!=b.S.dropped())throw std::runtime_error("fused update");
  for(U l=0;l<a.P.size();l++)if(!sameR(a.P[l],b.P[l]))throw std::runtime_error("pending fused update");
  checks++;
 }
 std::cout<<"{\"scope\":\"source-only fused full law vs prior exact enclosure implementation\",\"checks\":"<<checks<<",\"bytes\":"<<H<<"}"<<std::endl;
}
int main(int argc,char**argv){
 auto begin=Clock::now();
 try{
 if(argc!=4&&argc!=8)throw std::invalid_argument("CP expectedSHA control OR CP expectedSHA paired raw expectedSHA expectedBytes seconds");
 std::string wire=read(argv[1]);Hash cp;cp.add(wire.data(),wire.size());if(cp.finish()!=argv[2])throw std::runtime_error("frozen AIPC SHA");
 Param B=Param::parse(wire);std::string mode=argv[3];
 if(mode=="control"&&argc==4){check_control(B);return 0;}
 if(mode!="paired"||argc!=8)throw std::invalid_argument("paired args");
 std::string path=argv[4],sha=argv[5];U N=std::stoull(argv[6]);double seconds=std::stod(argv[7]);if(seconds<=0)throw std::invalid_argument("explicit wall cap");
 U mem=memavail()/2,H=horizon_bound(B,N,mem);if(!H)throw std::length_error("no memory admitted full-law prefix");
 U K=std::min(B.K,H),cap=checked(W(1)+intervals(H,B.K)),ring=ring_bound(K),pending=checked((W(K)+1)*2*sizeof(R));
 // Full fixed input identity checked before constructing/scoring either
 // model; stream precheck bytes, not retained source history.
 {std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("FIT file");Hash h;std::array<char,65536>buf;U n=0;
  while(f){f.read(buf.data(),buf.size());size_t k=f.gcount();if(k){h.add(buf.data(),k);n+=k;}}
  if(n!=N||h.finish()!=sha)throw std::runtime_error("FIT hash/length");
 }
 double precheck=elapsed(begin);if(precheck>=seconds)throw std::runtime_error("wall before model");
 auto prep=Clock::now();PObserver A(B,H,cap,ring,false,0,H,pending),Z(B,H,cap,ring,false,2,H,pending);
 double preparation=elapsed(prep);std::ifstream f(path,std::ios::binary);Hash prefix;U n=0,eq=0;double ta=0,tz=0,worst=0;std::string reason="fixed_horizon";long double maxrel=0;
 // Predeclared equal history, alternating arm evaluation order.
 // Time admission before each byte uses observed max complete paired
 // step as remaining-work estimate (not a theorem on OS scheduler).
 // No output probability affects selection, and both arms consume
 // exactly the same maximal reached prefix.
 while(n<H){
  if(elapsed(begin)+worst>=seconds){reason="wall_cap";break;}
  if(rss()>mem){reason="observed_RSS_cap";break;}
  char ch;if(!f.get(ch))throw std::runtime_error("approved prefix missing");unsigned c=uint8_t(ch);
  auto step=Clock::now();FullStep a,z;auto t=Clock::now();
  if(n%2){z=full_step(Z,c);tz+=elapsed(t);t=Clock::now();a=full_step(A,c);ta+=elapsed(t);}
  else{a=full_step(A,c);ta+=elapsed(t);t=Clock::now();z=full_step(Z,c);tz+=elapsed(t);}
  for(unsigned b=0;b<256;b++){if(!sameR(a.law[b],z.law[b]))throw std::runtime_error("shared/split full-law inequality");eq++;maxrel=std::max(maxrel,rel_width(a.law[b]));}
  if(!sameR(a.observed,z.observed)||!sameR(A.A,Z.A)||!sameR(A.T,Z.T)||A.S.used()!=Z.S.used()||A.S.dropped()!=Z.S.dropped()||A.S.N.size()!=Z.S.N.size())throw std::runtime_error("same-history state inequality");
  prefix.add(&ch,1);n++;worst=std::max(worst,elapsed(step));
 }
 std::string ps=prefix.finish();double total=elapsed(begin);
 std::cout<<"{\"scope\":\"one matched-history full 256 raw next-law+causal update FIT prefix, no model selection\",\"input_SHA\":\""<<sha<<"\",\"input_bytes\":"<<N<<",\"prefix_SHA\":\""<<ps<<"\",\"fixed_memory_horizon\":"<<H<<",\"processed_prefix_bytes\":"<<n
  <<",\"partial\":"<<(n<N?"true":"false")<<",\"stop\":\""<<reason<<"\",\"full_probability_enclosures_equal\":"<<eq<<",\"per_byte_selected_state_equal\":"<<n
  <<",\"copy_model_SHA\":\""<<argv[2]<<"\",\"source_node_cap\":"<<cap<<",\"recent_record_cap\":"<<ring<<",\"mem_admission_KiB\":"<<mem<<",\"named_admission_forecast_bytes\":"<<checked(named_bound(B,H))
  <<",\"pending_payload_each\":"<<pending<<",\"max_relative_width_fp_report\":"<<double(maxrel)<<",\"complete_boundary_mass\":";printR(A.A);std::cout<<",\"censored_prefix_mass\":";printR(A.T);
 std::cout<<",\"shared_seconds\":"<<ta<<",\"split_seconds\":"<<tz<<",\"max_observed_paired_step_seconds\":"<<worst<<",\"input_precheck_seconds\":"<<precheck<<",\"provider_preparation_seconds\":"<<preparation
  <<",\"total_seconds\":"<<total<<",\"wall_cap_seconds\":"<<seconds<<",\"peak_RSS_KiB\":"<<rss()<<",\"shared\":";shared_json(A.S);std::cout<<",\"split\":";shared_json(Z.S);
 std::cout<<"}"<<std::endl;return n?0:2;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}

