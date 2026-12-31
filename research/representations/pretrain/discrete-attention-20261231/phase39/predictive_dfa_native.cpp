// Exact native byte generator for PDA1 controller + Dirichlet memory.
// Dense/sparse row choice by physical allocated payload, no probability loss.
#define APQ_UTF8_NO_MAIN
#include "apq_utf8.cpp"
struct PRow{
 vector<pair<uint8_t,U>>a;unique_ptr<array<U,256>>d;U n=0;
 U get(int y)const{if(d)return (*d)[y];for(auto [k,v]:a)if(k==y)return v;return 0;}
 void add(int y){assert(n!=numeric_limits<U>::max());n++;if(d){(*d)[y]++;return;}for(auto&[k,v]:a)if(k==y){v++;return;}a.push_back({(uint8_t)y,1});
  if(a.capacity()*sizeof(a[0])>=sizeof(array<U,256>)){d=make_unique<array<U,256>>();d->fill(0);for(auto [k,v]:a)(*d)[k]=v;vector<pair<uint8_t,U>>().swap(a);}}
 int sample(RNG&r)const{assert(n);U z=r.below(n);if(d){for(int y=0;y<256;y++){U v=(*d)[y];if(z<v)return y;z-=v;}}else for(auto [k,v]:a){if(z<v)return k;z-=v;}assert(false);return 0;}
 size_t payload()const{return d?sizeof(*d):a.capacity()*sizeof(a[0]);}
};
struct PDA{
 Base B;RNG rng;vector<array<uint8_t,256>>F;vector<int>e;vector<PRow>rows;int q,s=0;U draws=0,base_draws=0,count_draws=0,mpz_draws=0;
 static vector<uint8_t> base(string cp){Reader r(cp);assert(r.tag()=="IAC1");return r.take(r.u(4));}
 PDA(string cp,string abi,U seed):B(abi,base(cp)),rng(seed),q(B.K){
  Reader r(cp);assert(r.tag()=="IAC1");r.take(r.u(4));string tag=r.tag();vector<uint8_t>ba;
  if(tag=="PDA1"){ba=r.take(r.u(2));int S=r.u(1);assert(S>=2&&S<=255);F.resize(S);for(auto&f:F){int d=r.u(1),m=r.u(1);assert(d<S);f.fill(d);set<int>seen;for(int j=0;j<m;j++){int y=r.u(1),v=r.u(1);assert(v<S&&v!=d&&seen.insert(y).second);f[y]=v;}}assert(r.p==r.d.size());}
  else{assert(tag=="BAS1");F.resize(1);F[0].fill(0);r.p-=4;ba=r.take(r.d.size()-r.p);}
  Reader a(move(ba));assert(a.tag()=="BAS1");int def=(int16_t)a.u(2),n=a.u(2);e.assign(B.K+1,def);set<int>seen;for(int i=0;i<n;i++){int k=a.u(2),v=(int16_t)a.u(2);assert(k<=B.K&&seen.insert(k).second);e[k]=v;}assert(a.p==a.d.size());rows.resize((B.K+1)*F.size());
 }
 PRow&row(){return rows[(size_t)q*F.size()+s];}
 const PRow&row()const{return rows[(size_t)q*F.size()+s];}
 int base_sample(){auto*v=B.Qv.data()+size_t(B.cls(q))*255;int h=1,y=0;for(int i=0;i<8;i++){int b=rng.below(U(256))<v[h-1];y=(y<<1)|b;h=2*h+b;}return y;}
 int draw(){draws++;auto&R=row();int a=max(e[q],0),b=max(-e[q],0);bool use;
  if(a<64&&b<64&&R.n<=(numeric_limits<U>::max()-(U(1)<<a))>>(b)){
   U A=U(1)<<a,N=R.n<<b;use=rng.below(A+N)<A;
  }else{mpz_draws++;Z A=Z(1)<<a,N=Z(R.n)<<b;use=rng.below(A+N)<A;}
  if(use){base_draws++;return base_sample();}count_draws++;return R.sample(rng);
 }
 pair<Z,Z> rawmass(int y)const{Z a=Z(1)<<max(e[q],0),z=Z(1)<<max(-e[q],0);auto&R=row();return {a*B.num(q,y)+(z*R.get(y)<<64),(a+z*R.n)<<64};}
 void observe(int y){row().add(y);q=B.go(q,y);s=F[s][y];}
 int conditional(const vector<int>&A){vector<Z>w;Z z=0;for(int y:A){auto m=rawmass(y).first;w.push_back(m);z+=m;}Z u=rng.below(z);for(size_t i=0;i<A.size();i++){if(u<w[i])return A[i];u-=w[i];}assert(false);return 0;}
};
int main(int argc,char**argv){assert(argc==10);auto t=chrono::steady_clock::now();auto sec=[&](){return chrono::duration<double>(chrono::steady_clock::now()-t).count();};PDA d(argv[1],argv[2],stoull(argv[7]));bool valid=string(argv[8])=="utf8";bool check=string(argv[9])!="-";ofstream ledger;if(check)ledger.open(argv[9]);int pre=stoi(argv[4]),gen=stoi(argv[5]);assert(pre>=0&&gen>0);double init=sec();ifstream f(argv[3],ios::binary);UTF8 u;
 auto emit=[&](int y){if(check){auto m=d.rawmass(y);ledger<<d.q<<" "<<d.s<<" "<<y<<" "<<m.first<<" "<<m.second<<endl;}if(valid)assert(u.consume(y));d.observe(y);};
 for(int i=0;i<pre;i++){int y=f.get();assert(y>=0);emit(y);}double prefill=sec()-init,start=sec();size_t rejected=0,forced=0;vector<uint8_t>out;out.reserve(gen);
 for(int i=0;i<gen;i++){int y=-1;if(!valid)y=d.draw();else{auto A=u.mask(gen-i);assert(!A.empty());for(size_t k=0;k<A.size();k++){int z=d.draw();if(u.allow(z,gen-i)){y=z;break;}rejected++;}if(y<0){y=d.conditional(A);forced++;}}emit(y);out.push_back(y);}
 if(valid)assert(!u.remain);double gt=sec()-start;ofstream o(argv[6],ios::binary);o.write((char*)out.data(),out.size());o.close();size_t used=0,payload=0,dense=0;for(auto&R:d.rows){used+=R.n>0;payload+=R.payload();dense+=!!R.d;}
 struct rusage r;getrusage(RUSAGE_SELF,&r);cout<<setprecision(15)<<"{\"generated\":"<<gen<<",\"prefill\":"<<pre<<",\"utf8_constraint\":"<<(valid?"true":"false")<<",\"raw_law_factor_ledger\":"<<(check?"true":"false")<<",\"init_seconds\":"<<init<<",\"prefill_seconds\":"<<prefill<<",\"generation_seconds\":"<<gt<<",\"complete_seconds\":"<<sec()<<",\"raw_bytes_per_second\":"<<gen/gt<<",\"base_draws\":"<<d.base_draws<<",\"count_draws\":"<<d.count_draws<<",\"mpz_draws\":"<<d.mpz_draws<<",\"utf8_rejects\":"<<rejected<<",\"utf8_direct_fallback\":"<<forced<<",\"rows_touched\":"<<used<<",\"dense_rows\":"<<dense<<",\"row_objects_bytes\":"<<d.rows.size()*sizeof(PRow)<<",\"allocated_count_payload_bytes\":"<<payload<<",\"rss_kib\":"<<r.ru_maxrss<<"}"<<endl;
}
