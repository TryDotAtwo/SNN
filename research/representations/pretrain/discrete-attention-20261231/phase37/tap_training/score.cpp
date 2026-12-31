// Frozen TAP2 conditional likelihood scorer. No training or source selection.
// Build: g++ -std=c++17 -O3 -fno-fast-math -ffp-contract=off score.cpp -o score
// Call: score RAW VALID_EVENTS TAP2_CP INNER_UAP1_CP
#define main generic_tap_fit
#include "fit.cpp"
#undef main
struct Reader{
 const string &x;size_t p=0;
 uint8_t u8(){if(p>=x.size())throw runtime_error("wire EOF");return uint8_t(x[p++]);}
 uint32_t un(unsigned n){uint32_t r=0;for(unsigned i=0;i<n;i++)r|=uint32_t(u8())<<(8*i);return r;}
 uint64_t var(){uint64_t r=0;for(int k=0;k<64;k+=7){auto a=u8();if(k==63&&(a&127)>1)throw runtime_error("varuint overflow");r|=uint64_t(a&127)<<k;if(a<128){if(k&&a==0)throw runtime_error("noncanonical varuint");return r;}}throw runtime_error("varuint");}
 string bytes(uint64_t n){if(n>x.size()-p)throw runtime_error("length");string a=x.substr(p,n);p+=n;return a;}
};
vector<uint8_t> utf8_prefix(const string&x,bool complete){
 vector<uint8_t>bd(x.size());int left=0;unsigned lo=128,hi=191;
 for(size_t i=0;i<x.size();i++){unsigned c=uint8_t(x[i]);bd[i]=left==0;
  if(left){if(c<lo||c>hi)throw runtime_error("invalid UTF8 continuation");left--;lo=128;hi=191;}
  else if(c<128){}
  else if(c>=194&&c<=223){left=1;}
  else if(c>=224&&c<=239){left=2;lo=c==224?160:128;hi=c==237?159:191;}
  else if(c>=240&&c<=244){left=3;lo=c==240?144:128;hi=c==244?143:191;}
  else throw runtime_error("invalid UTF8 start");
 }
 if(complete&&left)throw runtime_error("incomplete token");return bd;
}
struct Rule{int g;string w;};
unordered_map<uint32_t,Rule> parse(const string&cp,const string&inner,int&mode){
 if(cp==inner){mode=-1;return {};}
 Reader a{cp};if(a.bytes(4)!="TAP2")throw runtime_error("tag");if(a.bytes(a.un(4))!=inner)throw runtime_error("inner mismatch");
 mode=a.u8();uint64_t m=a.un(2);if(!m)throw runtime_error("empty MAP");
 unordered_map<uint32_t,Rule>r;
 auto tok=[&](){string w=a.bytes(a.var());if(w.empty())throw runtime_error("empty token");utf8_prefix(w,true);return w;};
 auto install=[&](uint64_t q,int g,string w){if(q>UINT32_MAX||g<=0||g>255||!r.emplace(uint32_t(q),Rule{g,move(w)}).second)throw runtime_error("invalid rule");};
 if(mode==0){for(uint64_t j=0;j<m;j++){uint64_t q=a.var();int g=a.u8();install(q,g,tok());}}
 else if(mode==1||mode==2){
  uint64_t k=a.var();if(!k||k>m)throw runtime_error("dictionary count");vector<string>w;set<string>seen;
  for(uint64_t j=0;j<k;j++){w.push_back(tok());if(!seen.insert(w.back()).second)throw runtime_error("duplicate token");}
  if(mode==1){for(uint64_t j=0;j<m;j++){uint64_t q=a.var();int g=a.u8();uint64_t z=a.var();if(z>=w.size())throw runtime_error("id");install(q,g,w[z]);}}
  else{uint64_t Q=a.var();if(Q>uint64_t(UINT32_MAX)+1||Q>cp.size()-a.p)throw runtime_error("dense map length");
   for(uint64_t q=0;q<Q;q++){uint64_t z=a.var();if(z){if(z>w.size())throw runtime_error("id");install(q,a.u8(),w[z-1]);}}}
 }else throw runtime_error("mode");
 if(r.size()!=m||a.p!=cp.size())throw runtime_error("map framing");return r;
}
struct Event{uint32_t q;uint8_t bd;double l,h;};
int main(int argc,char**argv){
 if(argc!=5){cerr<<"RAW VALID_EVENTS TAP2_CP INNER_UAP1_CP\n";return 1;}
 auto start=Clock::now();string raw=load(argv[1]),cp=load(argv[3]),inner=load(argv[4]);int mode;
 auto r=parse(cp,inner,mode);auto bd=utf8_prefix(raw,false);uint64_t T=raw.size();ifstream f(argv[2],ios::binary);
 if(readn<uint64_t>(f)!=T)throw runtime_error("T");vector<Event>v(T);
 for(uint64_t t=0;t<T;t++){v[t].q=readn<uint32_t>(f);v[t].bd=readn<uint8_t>(f);v[t].l=readn<double>(f);v[t].h=readn<double>(f);
  if(v[t].bd!=bd[t]||!(v[t].l>0&&v[t].l<=v[t].h&&v[t].h<=1))throw runtime_error("event enclosure");}
 if(f.peek()!=EOF)throw runtime_error("event framing");
 size_t L=1;for(auto&kv:r)L=max(L,kv.second.w.size());vector<I>a(L+1);a[0]={num(1),num(1)};
 uint64_t offered=0,matched=0,censored=0;
 auto accum=[&](I &b,I x){b.lo=add(b.lo,x.lo,-1);b.hi=add(b.hi,x.hi,1);};
 for(uint64_t t=0;t<T;t++){
  I z=a[t%(L+1)];a[t%(L+1)]={};auto it=bd[t]?r.find(v[t].q):r.end();int g=it==r.end()?0:it->second.g;
  if(g){
   offered++;S f=num(1-g/256.);accum(a[(t+1)%(L+1)],{mul(z.lo,f,-1),mul(z.hi,f,1)});
   const string&w=it->second.w;uint64_t n=min<uint64_t>(w.size(),T-t);if(memcmp(raw.data()+t,w.data(),n)==0){
    matched++;censored+=n<w.size();if(t+n<T&&!bd[t+n])throw runtime_error("native endpoint");
    I b={mul(z.lo,num(g/256.),-1),mul(z.hi,num(g/256.),1)};
    for(uint64_t j=t;j<t+n;j++){b.lo=divi(b.lo,num(v[j].h),-1);b.hi=divi(b.hi,num(v[j].l),1);}
    accum(a[(t+n)%(L+1)],b);
   }
  }else accum(a[(t+1)%(L+1)],z);
 }
 I score=a[T%(L+1)];int64_t bytes=int64_t(cp.size())-inner.size();I price=score;price.lo.e-=8*bytes;price.hi.e-=8*bytes;
 cout<<"{\"bytes\":"<<T<<",\"rules\":"<<r.size()<<",\"mode\":"<<mode<<",\"offered_sites\":"<<offered<<",\"matched_edges\":"<<matched<<",\"censored_edges\":"<<censored<<",\"ring_lanes\":"<<L+1<<",\"added_bytes\":"<<bytes<<",\"total_bytes\":"<<cp.size()<<",\"raw_score\":";pairjson(cout,score);cout<<",\"paid_score\":";pairjson(cout,price);
 cout<<",\"raw_bits_display\":["<<setprecision(17)<<log2s(score.lo)<<","<<log2s(score.hi)<<"],\"paid_bits_display\":["<<log2s(price.lo)<<","<<log2s(price.hi)<<"],\"paid_sign\":\""<<(cmp(price.lo,num(1))>0?"positive":cmp(price.hi,num(1))<=0?"nonpositive":"unresolved")<<"\",\"seconds\":"<<seconds(start)<<"}\n";
 return 0;
}
