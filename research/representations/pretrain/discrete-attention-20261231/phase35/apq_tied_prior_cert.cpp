#include "integer_log_bounds.h"
#define main original_main
#include "aex_native_quantized_ppm_int.cpp"
#undef main
// Shared raw input makes all provider factors exogenous to ticket values.
// Each q has independent posterior. Evaluate tied prior replacements only
// until candidate and incumbent ticket vectors coalesce at each q.
using Tickets=vector<uint8_t>;
struct Step{Tickets next;Z mass;pair<int64_t,int64_t> bound;double bits;};
Step step(const Tickets&w,const vector<Z>&num,const IntegerLogBounds&logs){
 int J=w.size();vector<Z> f(J);Z total=0;for(int j=0;j<J;j++){f[j]=Z(w[j])*num[j];total+=f[j];assert(f[j]>0);}
 int base=257-J,sum=0;vector<int> t(J);
 for(int j=0;j<J;j++){Z n=f[j]*base,q;mpz_cdiv_q(q.get_mpz_t(),n.get_mpz_t(),total.get_mpz_t());t[j]=q.get_ui();sum+=t[j];}
 assert(sum<=256);
 while(sum<256){int best=0;for(int j=1;j<J;j++)if(Z(t[j])*f[best]<Z(t[best])*f[j])best=j;t[best]++;sum++;}
 Tickets v;for(int j=0;j<J;j++){assert(t[j]>0&&t[j]<256&&Z(t[j])*total>=Z(base)*f[j]);v.push_back(t[j]);}
 return {move(v),total,logs.bound(total),l2z(total)};
}
struct Product{vector<Z> a;vector<bool> has;void mul(Z p){if(p==1)return;size_t i=0;while(i<has.size()&&has[i]){p*=a[i];has[i]=false;i++;}if(i==has.size()){has.push_back(true);a.push_back(move(p));}else{has[i]=true;a[i]=move(p);}}Z get(){Z z=1;for(size_t i=0;i<a.size();i++)if(has[i])z*=a[i];return z;}};
struct Variant{int from,to;Tickets prior;long double delta=0;__int128 lo=0,hi=0;uint64_t eval=0,merged=0;};
int main(int argc,char**argv){
 auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};
 QDec d(argv[1],argv[2]);IntegerLogBounds logs;Tickets W;for(auto&e:d.m.e)W.push_back(e.k);int J=W.size(),K=d.B.K+1;
 vector<Variant> V;for(int a=0;a<J;a++)if(W[a]>1)for(int b=0;b<J;b++)if(a!=b&&a==stoi(argv[4])&&b==stoi(argv[5])){auto v=W;v[a]--;v[b]++;V.push_back({a,b,move(v)});}
 // Each row lazily initialized when q first occurs. Each candidate once
 // merged with incumbent is removed for the entire remaining raw suffix.
 assert(V.size()==1);Product P,Q;vector<vector<pair<int,Tickets>>> live(K);vector<Tickets> incumbent(K);vector<bool> seen(K);
 uint64_t n=0,states=0,unique=0,active_events=0,total_candidates=0;
 ifstream in(argv[3],ios::binary);
 for(int y;(y=in.get())>=0;n++){
  int q=d.q;
  if(!seen[q]){seen[q]=true;states++;incumbent[q]=W;for(size_t j=0;j<V.size();j++)live[q].push_back({j,V[j].prior});}
  if(!live[q].empty()){
   active_events++;vector<Rat>r;U b=d.B.num(q,y);for(auto&e:d.m.e){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*b+c.L*d.C[(size_t)q*256+y]+c.G*d.Y[y],c.D});}}
   Z D=1;for(auto&x:r)D=lcmz(D,x.d);vector<Z> nums;for(auto&x:r)nums.push_back(x.n*(D/x.d));
   auto old=step(incumbent[q],nums,logs);incumbent[q]=old.next;
   map<Tickets,Step> cache;
   vector<pair<int,Tickets>> next;next.reserve(live[q].size());
   for(auto &[j,t]:live[q]){
    auto it=cache.find(t);if(it==cache.end()){it=cache.emplace(t,step(t,nums,logs)).first;unique++;}
    auto &a=it->second;auto &v=V[j];v.eval++;total_candidates++;
    if(a.mass!=old.mass){Z gcd;mpz_gcd(gcd.get_mpz_t(),a.mass.get_mpz_t(),old.mass.get_mpz_t());P.mul(a.mass/gcd);Q.mul(old.mass/gcd);v.delta+=a.bits-old.bits;v.lo+=(__int128)a.bound.first-old.bound.second;v.hi+=(__int128)a.bound.second-old.bound.first;}
    if(a.next==old.next){v.merged++;}else next.push_back({j,a.next});
   }
   live[q]=move(next);
  }
  d.advance(y);
  if((n&(n+1))==0)cerr<<"progress "<<n+1<<" "<<sec()<<" "<<active_events<<" "<<unique<<" "<<total_candidates<<endl;
 }
 cout<<setprecision(15)<<"{\"bytes\":"<<n<<",\"observed_states\":"<<states<<",\"active_events\":"<<active_events<<",\"unique_updates\":"<<unique<<",\"joint_candidate_observations\":"<<total_candidates<<",\"dense_candidate_observations\":"<<n*V.size()<<",\"seconds\":"<<sec()<<",\"scale\":"<<logs.S<<",\"candidates\":[";
 int best=-1;for(size_t i=0;i<V.size();i++){auto &v=V[i];if(best<0||v.lo>V[best].lo)best=i;if(i)cout<<",";cout<<"{\"from\":"<<v.from<<",\"to\":"<<v.to<<",\"gain_display_bits\":"<<(double)v.delta<<",\"gain_lower_scaled\":\""<<IntegerLogBounds::str(v.lo)<<"\",\"gain_upper_scaled\":\""<<IntegerLogBounds::str(v.hi)<<"\",\"evaluated\":"<<v.eval<<",\"coalesced_states\":"<<v.merged<<"}";}
 Z u=P.get(),v=Q.get();int c=mpz_cmp(u.get_mpz_t(),v.get_mpz_t());cout<<"],\"best_certified_lower\":"<<best<<",\"exact_gain_sign\":"<<c<<",\"numerator_bits\":"<<mpz_sizeinbase(u.get_mpz_t(),2)<<",\"denominator_bits\":"<<mpz_sizeinbase(v.get_mpz_t(),2)<<",\"complete_sec\":"<<sec()<<"}"<<endl;
}
