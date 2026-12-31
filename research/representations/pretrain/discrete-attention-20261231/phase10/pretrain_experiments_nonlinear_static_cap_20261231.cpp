// Checkpoint-cap-matched factorized stateless control; no DEV access.
// Build factor_lib.hpp from factor.cpp by renaming its final main to factor_main.
#include "factor_lib.hpp"
struct MatchCandidate{Spec s;vector<FRow> rows;double net=0;};
MatchCandidate bounded(DeltaEval&ev,const Spec&s,size_t bytes,size_t wrapper){
 MatchCandidate out;out.s=s;if(bytes<wrapper+s.bytes()+3)return out;
 size_t rowcap=(bytes-wrapper-s.bytes())/3;
 ev.score(activate(s,ev.d.raw),false);vector<pair<double,FRow>> gains;
 for(int c=0;c<NC;c++){double g=-min(ev.gp[c],ev.gm[c]);if(g>24)gains.push_back({g,{uint16_t(c),int8_t(ev.gp[c]<=ev.gm[c]?1:-1)}});}
 sort(gains.begin(),gains.end(),[](auto a,auto b){if(a.first!=b.first)return a.first>b.first;return a.second.c<b.second.c;});
 for(size_t i=0;i<min(rowcap,gains.size());i++){out.net+=gains[i].first-24;out.rows.push_back(gains[i].second);}
 out.net-=8*(s.bytes()+wrapper);return out;
}
Tout readtree(const string&p,const vector<uint8_t>&b){
 ifstream f(p,ios::binary);char h[4];f.read(h,4);if(string(h,4)!="SBT1"||get(f,4)!=b.size())throw runtime_error("tree header");
 for(auto x:b)if(get(f,1)!=x)throw runtime_error("mismatched common");
 Tout o;auto n=get(f,4);for(uint32_t j=0;j<n;j++){uint16_t c=get(f,2);uint8_t k=get(f,1);auto path=get(f,k);uint8_t q=get(f,1);o.rows.push_back({c,k,q,path});}
 if(f.peek()!=EOF)throw runtime_error("tree trailing");return o;
}
int main(int ac,char**av){
 if(ac!=7)return 1;initlogs();cout.precision(17);Data d(readall(av[1]));auto st=Clock::now();auto sec=[&](){return chrono::duration<double>(Clock::now()-st).count();};
 auto [b,m,r]=loadcp(av[2]);auto base=readall(av[2]),treebytes=readall(av[3]);auto q=base_tickets(d,b,readtree(av[3],base));
 size_t cap=stoull(av[4]);double limit=stod(av[5]);string dest=av[6];if(cap<treebytes.size())throw runtime_error("cap");
 auto a=alphabet(d);vector<Spec> all;Spec s;s.type=1;all.push_back(s);
 for(int lag=1;lag<=5;lag++){for(int bit=0;bit<8;bit++){Spec s;s.type=2;s.lag=lag;s.arg=bit;all.push_back(s);}
  for(auto x:a){Spec s;s.type=3;s.lag=lag;s.arg=x;all.push_back(s);}}
 vector<Feature> feats;OddsTape e(d.raw.size());double train=rawloss(d,q,e,0);uint64_t evals=0,activebyte=0;bool timed=false;
 auto choose=[&](DeltaEval&ev,size_t bytes,size_t wrapper){MatchCandidate best;for(auto s:all){if(sec()>=limit){timed=true;break;}auto x=bounded(ev,s,bytes,wrapper);if(x.net>best.net)best=move(x);}return best;};
 bool changed=true;
 while(changed&&sec()<limit){
  changed=false;size_t oldbytes=fbytes(treebytes.size(),feats);
  if(cap>=oldbytes+5+3){
   DeltaEval ev(d,q,e,feats.size());auto best=choose(ev,cap-oldbytes,feats.empty()?10:0);
   evals+=ev.calls;activebyte+=ev.activebyte;
   if(best.net>0){Feature f{best.s,move(best.rows)};applyfeature(d,e,f.s,f.rows,1);feats.push_back(f);
    double after=rawloss(d,q,e,feats.size());size_t size=fbytes(treebytes.size(),feats);
    if(size<=cap&&after+8*size<train+8*oldbytes){changed=true;train=after;
     cout<<"CADD features="<<feats.size()<<" bytes="<<size<<" nll="<<train<<" "<<fspec(f.s)<<" rows="<<f.rows.size()<<" sec="<<sec()<<"\n"<<flush;}
    else{applyfeature(d,e,f.s,f.rows,-1);feats.pop_back();}
   }
  }
  for(size_t j=0;j<feats.size()&&sec()<limit;){
   size_t oldsize=fbytes(treebytes.size(),feats);auto f=feats[j];applyfeature(d,e,f.s,f.rows,-1);
   size_t remain=feats.size()==1?treebytes.size():oldsize-f.bytes();size_t wrapper=feats.size()==1?10:0;
   DeltaEval ev(d,q,e,feats.size()-1);auto best=choose(ev,cap-remain,wrapper);
   evals+=ev.calls;activebyte+=ev.activebyte;
   bool keep=best.net>0;Feature candidate{best.s,move(best.rows)};
   if(keep)applyfeature(d,e,candidate.s,candidate.rows,1);
   size_t aftersize=keep?remain+wrapper+candidate.bytes():remain;
   double after=rawloss(d,q,e,feats.size());
   if(aftersize<=cap&&after+8*aftersize<train+8*oldsize){
    changed=true;train=after;if(keep){feats[j]=move(candidate);j++;}else feats.erase(feats.begin()+j);
    cout<<"CEDIT features="<<feats.size()<<" bytes="<<aftersize<<" nll="<<train<<" sec="<<sec()<<"\n"<<flush;
   }else{if(keep)applyfeature(d,e,candidate.s,candidate.rows,-1);applyfeature(d,e,f.s,f.rows,1);j++;}
  }
 }
 writemodel(dest,treebytes,feats);size_t size=fbytes(treebytes.size(),feats);
 assert(filesize(dest)==size&&size<=cap);
 cout<<"CFIT bytes="<<size<<" nll="<<train<<" features="<<feats.size()<<" evaluations="<<evals<<" activebyte="<<activebyte<<" sec="<<sec()<<" timed="<<(timed||sec()>=limit)<<"\n";
}
