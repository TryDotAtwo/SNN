// Exact grouped causal occurrence counts, numerical all-use derivative proposal.
#include "semantic_context_copy_dual.cpp"
#include <cmath>
struct LiftStats {U positions=0,lengths=0,rank_rows=0,group_slots=0,positive_visits=0,den_updates=0,strict_visits=0,named_peak=0;double seconds=0;};
struct LiftRec {U key;UI pos,group;};
extern "C" int sio_feature_lift(void*h,const UI*Q,const UI*D,U nq,U nd,U inputK,const double*L,const double*Ld,const double*Ls,U memory,double seconds,double*out,LiftStats*st) noexcept {
 try {
  if(!h||!Q||!D||!L||!Ld||!Ls||!out||!st||!nq||!nd)return 1;
  auto t=Clock::now();const auto&R=*static_cast<CWRanks*>(h);U N=R.N,K=R.K;if(inputK!=K)throw Halt("lift dense length");
  if(N>=UINT32_MAX||nq>UINT32_MAX||nd>UINT32_MAX||W(nq)*nd>SIZE_MAX/sizeof(double))throw Halt("lift width");
  W fixed=W(nq)*nd*sizeof(double)+W(nd)*sizeof(U);
  // Dense input coefficients are charged explicitly, though caller owns them.
  fixed+=W(N)*(K+2)*sizeof(double)+W(2)*N*sizeof(UI);
  W scratch=W(N)*(sizeof(LiftRec)+2*sizeof(UI)+sizeof(U)+sizeof(UI))+W(N+1)*sizeof(UI);
  if(fixed+scratch>memory||fixed+scratch>SIZE_MAX)throw Halt("lift named payload");
  *st={};st->positions=N;st->named_peak=checked(fixed+scratch);
  std::fill(out,out+nq*nd,0.);
  constexpr UI NIL=UINT32_MAX;
  for(U i=0;i<N;i++)if((Q[i]!=NIL&&Q[i]>=nq)||(D[i]!=NIL&&D[i]>=nd))throw Halt("lift key");
  std::vector<U>den(nd,0);
  // Every increment adds exactly one admissible interval with start p=i-j.
  for(U i=1;i<N;i++){
   for(U j=1;j<=std::min(K,i);j++){UI b=D[i-j];if(b!=NIL){++den[b];++st->den_updates;}}
   UI a=Q[i];if(a!=NIL&&Ld[i]!=0)for(U b=0;b<nd;b++)out[U(a)*nd+b]-=Ld[i]*double(den[b]);
   if((i&65535)==0)checktime(t,seconds);
  }
  // One length at a time. Sort exact rank and key; allocate only observed
  // (substring, donor-group) slots; no hash collision or dense N*nd table.
  for(U l=1;l<=std::min(K,N);l++){
   U ns=N-l+1;std::vector<LiftRec>records;records.reserve(ns);
   for(U i=0;i<ns;i++)records.push_back({R.key(i,l),UI(i),D[i]});
   std::sort(records.begin(),records.end(),[](const LiftRec&a,const LiftRec&b){if(a.key!=b.key)return a.key<b.key;if(a.group!=b.group)return a.group<b.group;return a.pos<b.pos;});
   std::vector<UI>posrow(ns),posslot(ns,NIL),offs,groups;std::vector<U>count;
   offs.reserve(ns+1);groups.reserve(ns);count.reserve(ns);
   U i=0;while(i<ns){U e=i+1;while(e<ns&&records[e].key==records[i].key)++e;UI row=UI(offs.size());offs.push_back(UI(groups.size()));
    U j=i;while(j<e){U k=j+1;while(k<e&&records[k].group==records[j].group)++k;UI g=records[j].group,slot=NIL;
     if(g!=NIL){slot=UI(groups.size());groups.push_back(g);count.push_back(0);}
     for(U z=j;z<k;z++){posrow[records[z].pos]=row;posslot[records[z].pos]=slot;}j=k;
    }i=e;
   }offs.push_back(UI(groups.size()));st->rank_rows+=offs.size()-1;st->group_slots+=groups.size();++st->lengths;
   for(U p=0;p<ns;p++){
    if(p>=l){UI s=posslot[p-l];if(s!=NIL)++count[s];}
    UI a=Q[p];double weight=L[(l-1)*N+p];if(a!=NIL&&weight!=0){
     UI row=posrow[p];for(U s=offs[row];s<offs[row+1];s++)if(count[s]){out[U(a)*nd+groups[s]]+=weight*double(count[s]);++st->positive_visits;}
    }
    if((p&65535)==0)checktime(t,seconds);
   }
   checktime(t,seconds);
  }
  // Strict right-censor weights: longer donor lengths consistent with the suffix.
  for(U i=N> K?N-K+1:1;i<N;i++){
   U r=N-i;UI a=Q[i];double w=Ls[i];if(a==NIL||w==0||r>=K)continue;U key=R.key(i,r);
   for(U p=0;p+r<i;p++){UI b=D[p];if(b==NIL)continue;U z=std::min(K,i-p);if(z>r&&R.key(p,r)==key){out[U(a)*nd+b]+=w*double(z-r);++st->strict_visits;}}
   checktime(t,seconds);
  }
  st->seconds=elapsed(t);return 0;
 }catch(...){return 2;}
}
