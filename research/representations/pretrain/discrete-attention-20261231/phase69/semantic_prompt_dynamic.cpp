// Dynamic deterministic semantic word per fresh prompt. Reuse frozen
// positive affine recurrence; no common output bank or candidate search.
#include "semantic_prompt_dynamic_shared.hpp"
int main(int argc,char**argv){
 try{
  if(argc!=4)throw std::invalid_argument("packet named_budget seconds");auto begin=Clock::now();auto w=read(argv[1]);if(w.compare(0,4,"DMP1"))throw std::invalid_argument("DMP1");w.replace(0,4,"SPP1");PacketRead D(w);Param B=Param::parse(D.field());U a=D.u(),b=D.u(),cases=D.u(),mem=std::stoull(argv[2]);double secs=std::stod(argv[3]);if(!a||!b||!mem||secs<=0||cases>w.size())throw std::invalid_argument("contract");checked(W(a)+b);U completed=0,total_steps=0,refused=0;
  for(U t=0;t<cases;t++){
   RawCase X;X.prompt=D.field();std::string gold=D.field(),pred=D.field();if(gold.empty())throw std::invalid_argument("empty true cylinder");std::vector<std::string>words{gold},native;if(!pred.empty()){native.push_back(pred);if(pred!=gold)words.push_back(pred);Offer q;q.q.push_back(Q(1,1));q.r.push_back(outwardQ(q.q[0]));X.branch.emplace(0,std::move(q));}
   Candidates C(words);if(!C.prefix_free)throw std::invalid_argument("nonprefix-free complete answer cylinders");if(!native.empty()){Candidates NC(native);C.root=NC.root;C.suffix=NC.suffix;}ExposurePlan M(C,native);U n=C.word.size(),H=checked(W(X.prompt.size())+C.depth),L=std::min(H,B.K);const Offer*q=pred.empty()?nullptr:&X.branch.at(0);W extra=W(C.depth+4)*M.active_max*(W(L+3)*sizeof(R)+sizeof(U))+W(M.comparable)*(2*sizeof(R)+sizeof(U))+W(n)*4*sizeof(R);
   if(elapsed(begin)>secs)break;
   try{
    if(extra>=mem)throw std::length_error("affine dynamic memory");Layout l=layout(B,C,X.prompt.size(),mem-U(extra));std::vector<bool>all(n,true);Ordinary<R>Z(B,C,M,H,l,secs,begin);auto E=Z.run(X,all);auto V=combine(E,q,a,b,all);U p=pred==gold?0:1;total_steps+=Z.steps;completed++;
    std::cout<<"{\"case\":"<<t<<",\"active\":"<<(q?"true":"false")<<",\"prediction_matches\":"<<(!pred.empty()&&pred==gold?"true":"false")<<",\"launch_boundary\":";printR(E.launch_boundary);std::cout<<",\"base_correct\":";printR(V[0].cyl[0]);std::cout<<",\"semantic_correct\":";printR(V[0].cyl[1]);if(q){std::cout<<",\"semantic_predicted\":";printR(V[p].cyl[1]);}std::cout<<",\"steps\":"<<Z.steps<<",\"named_source\":"<<Z.S.peak_payload<<",\"journal_peak\":"<<Z.journal_peak<<"}"<<std::endl;
   }catch(const std::length_error&e){refused++;std::cout<<"{\"case\":"<<t<<",\"refused\":true}"<<std::endl;}
  }
  std::cout<<"{\"completed\":"<<completed<<",\"requested\":"<<cases<<",\"refused\":"<<refused<<",\"steps\":"<<total_steps<<",\"seconds\":"<<elapsed(begin)<<",\"peak_RSS_KiB\":"<<rss()<<"}"<<std::endl;return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
