// Exact generative TAP1 latent complete-token source on UAP1 base.
// Outer token path sampled; inner APQ observes EVERY raw byte.
#define APQ_UTF8_NO_MAIN
#include "apq_utf8.cpp"
struct Tok{
 int gate=0,bits=0;uint32_t D=0;vector<vector<uint8_t>>w;vector<uint32_t>t;bool conditional=false;map<uint32_t,pair<int,int>>rules;
 static uint64_t vint(Reader&r){uint64_t n=0;int s=0;while(true){U x=r.u(1);assert(s<64&&(s!=63||(x&127)<=1));n|=(x&127)<<s;if(!(x&128))return n;s+=7;}}
 static vector<uint8_t> word(Reader&r){auto n=vint(r);assert(n>0&&n<=r.d.size()-r.p);auto a=r.take(n);UTF8 s;for(auto y:a)assert(s.consume(y));assert(!s.remain);return a;}
 Tok(string cp){Reader r(cp);string tag=r.tag();assert(tag=="TAP1"||tag=="TAP2");auto inner=r.take(r.u(4));assert(inner.size()>=8&&string(inner.begin(),inner.begin()+4)=="UAP1");conditional=tag=="TAP2";
  if(!conditional){gate=r.u(1);bits=r.u(1);int M=r.u(2);assert(bits>=1&&bits<=16&&M>0&&M<=(1<<bits));D=1u<<bits;U sum=0;set<vector<uint8_t>>seen;
   for(int j=0;j<M;j++){auto a=word(r);assert(seen.insert(a).second);U k=M==1?D:r.u((bits+7)/8);assert(k>0&&k<=D);sum+=k;w.push_back(move(a));t.push_back(k);}assert(sum==D);
  }else{
   int mode=r.u(1),R=r.u(2);assert(mode>=0&&mode<=2&&R>0);set<vector<uint8_t>>seen;
   if(mode==0){for(int i=0;i<R;i++){U q=vint(r);int g=r.u(1);auto a=word(r);assert(q<=UINT32_MAX&&g>0&&rules.emplace(q,make_pair(g,(int)w.size())).second);w.push_back(move(a));}}
   else{U M=vint(r);assert(M>0&&M<=INT_MAX);for(U i=0;i<M;i++){auto a=word(r);assert(seen.insert(a).second);w.push_back(move(a));}
    if(mode==1){for(int i=0;i<R;i++){U q=vint(r);int g=r.u(1);U j=vint(r);assert(q<=UINT32_MAX&&g>0&&j<w.size()&&rules.emplace(q,make_pair(g,(int)j)).second);}}
    else{U K=vint(r);assert(K<=UINT32_MAX);for(U q=0;q<K;q++){U j=vint(r);if(j){int g=r.u(1);assert(j<=w.size()&&g>0);rules.emplace(q,make_pair(g,(int)(j-1)));}}assert(rules.size()==(size_t)R);}
   }
  }
  assert(r.p==r.d.size());
 }
 int gate_at(uint32_t q)const{if(!conditional)return gate;auto i=rules.find(q);return i==rules.end()?0:i->second.first;}
 int index_at(uint32_t q)const{auto i=rules.find(q);assert(i!=rules.end());return i->second.second;}
 int draw(RNG&r,uint32_t q){if(conditional)return index_at(q);U n=r.below(U(D));for(size_t j=0;j<t.size();j++){if(n<t[j])return j;n-=t[j];}assert(false);return 0;}
};
// Exact posterior over token suffixes on the externally observed prompt.
// Without this, resetting at prompt end would define a different law.
Q valid_observe(SampleDec&d,UTF8&s,int y){
 Q z=valid_mass(d,s);U b=d.B.num(d.q,y);vector<Rat>r;Z den=1;
 for(auto&e:d.m.e){if(e.g==2)r.push_back(ppm_scalar(*d.P[e.ppm],d.raw,y));else{auto c=d.coeff(e);r.push_back({c.A*b+c.L*d.C[size_t(d.q)*256+y]+c.G*d.Y[y],c.D});}den=lcmz(den,r.back().d);}
 Z num=0;auto*w=d.tk();for(size_t j=0;j<r.size();j++)num+=Z(w[j])*r[j].n*(den/r[j].d);
 Q p(num,den*256);p.canonicalize();p/=z;p.canonicalize();assert(p>0&&p<=1);
 d.qcommit(y,r,false);return p;
}
struct PromptPosterior{
 Q B=1;map<vector<uint8_t>,Q> pending;size_t max_pending=0;
 void observe(const Tok&t,SampleDec&d,UTF8&s,int y){
  assert(s.allow(y));uint32_t q=d.q;Q gate=s.remain?Q(0):frac(t.gate_at(q),256);Q p=valid_observe(d,s,y);
  Q b=B*(1-gate)*p;map<vector<uint8_t>,Q>next;
  auto emit=[&](const vector<uint8_t>&w,const Q&a){if(w[0]!=y||a==0)return;if(w.size()==1)b+=a;else next[vector<uint8_t>(w.begin()+1,w.end())]+=a;};
  for(auto&[w,a]:pending)emit(w,a);
  if(gate){if(t.conditional)emit(t.w[t.index_at(q)],B*gate);else for(size_t j=0;j<t.w.size();j++)emit(t.w[j],B*gate*frac(t.t[j],t.D));}
  Q sum=b;for(auto&[w,a]:next)sum+=a;assert(sum>0);B=b/sum;pending.clear();for(auto&[w,a]:next)pending[w]=a/sum;
  max_pending=max(max_pending,pending.size());assert(s.consume(y));
 }
 vector<uint8_t> pick(RNG&r){
  Z den=B.get_den();for(auto&[w,a]:pending)den=lcmz(den,a.get_den());
  Z z=r.below(den),b=B.get_num()*(den/B.get_den());if(z<b)return {};z-=b;
  for(auto&[w,a]:pending){Z n=a.get_num()*(den/a.get_den());if(z<n)return w;z-=n;}assert(false);return {};
 }
};
int main(int argc,char**argv){
 assert(argc>=8);auto st=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-st).count();};Tok t(argv[1]);SampleDec d(argv[1],argv[2],stoull(argv[7]));UTF8 s;ifstream f(argv[3],ios::binary);int pre=stoi(argv[4]),requested=stoi(argv[5]);for(auto&[q,v]:t.rules)assert(q<=(uint32_t)d.B.K);double init=sec();
 PromptPosterior posterior;for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);posterior.observe(t,d,s,y);}bool prompt_boundary=!s.remain;auto resume=posterior.pick(d.rng);double prefill=sec()-init,start=sec();vector<uint8_t>v;size_t tokens=0,token_bytes=0,base_bytes=0,rej=0,forced=0,draws=0;set<int>used;
 auto emit=[&](int y){assert(s.consume(y));d.observe(y);v.push_back(y);};
 size_t resumed=resume.size();for(auto y:resume)emit(y);
 // Stop after the requested minimum bytes once token and Unicode scalar
 // boundaries both complete, with no horizon-dependent truncation law.
 while(v.size()<(size_t)requested||s.remain){
  if(!s.remain&&d.rng.below(U(256))<(U)t.gate_at(d.q)){int j=t.draw(d.rng,d.q);used.insert(j);tokens++;token_bytes+=t.w[j].size();for(int y:t.w[j])emit(y);continue;}
  auto A=s.mask();int y=-1;size_t cap=A.size()*d.J;
  for(size_t j=0;j<cap;j++){int z=d.draw();draws++;if(s.allow(z)){y=z;break;}rej++;}
  if(y<0){y=direct_conditioned(d,A);forced++;}emit(y);base_bytes++;
 }
 assert(!s.remain&&token_bytes+base_bytes+resumed==v.size());double gen=sec()-start;ofstream out(argv[6],ios::binary);out.write((char*)v.data(),v.size());
 cout<<setprecision(15)<<"{\"requested_min_bytes\":"<<requested<<",\"generated\":"<<v.size()<<",\"prompt_initial_complete\":"<<(prompt_boundary?"true":"false")<<",\"prompt_plus_output_utf8_valid\":true,\"native_tokens\":"<<tokens<<",\"native_token_bytes\":"<<token_bytes<<",\"base_bytes\":"<<base_bytes<<",\"distinct_native_tokens\":"<<used.size()<<",\"base_draws\":"<<draws<<",\"base_rejected\":"<<rej<<",\"base_direct_fallback\":"<<forced<<",\"init_sec\":"<<init<<",\"prefill_sec\":"<<prefill<<",\"gen_sec\":"<<gen<<",\"bytes_per_sec\":"<<v.size()/gen<<",\"complete_sec\":"<<sec()<<"}"<<endl;return 0;
}
