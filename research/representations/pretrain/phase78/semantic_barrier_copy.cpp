// Proper causal barrier pushforward of the existing COPY emitter. Observed
// hit positions are supplied by a frozen causal predicate, not evaluator IDs.
// Reuse exact strict donor counts from existing CutHandle, keep original
// literal/semantic law and original unbarriered base denominator.
#include "semantic_prefix_cuts.cpp"
struct BarrierStats{U cuts,old_terms,new_terms,merged_strict,removed_longer,removed_censor,named_clone,strict_named;double transform_seconds,score_seconds,total_seconds;};
extern "C" int sio_barrier_score(void*h,const UI*hits,U nh,const void*ns,U n,U ga,U gb,I fee,U memory,double seconds,SIOScore*out,BarrierStats*stats)noexcept{
 try{
  if(!h||!hits||!nh||!out||!stats)return 1;auto start=Clock::now();auto&A=*static_cast<SIHandle*>(h);auto&old=*A.C;U N=A.raw.size();for(U j=0;j<nh;j++)if(!hits[j]||hits[j]>N||(j&&hits[j]<=hits[j-1]))throw Halt("ordered causal barriers");
  W payload=W(old.off.size())*sizeof(U)+W(old.censor.size())*sizeof(U)+W(old.counts.size())*sizeof(UI);if(payload>=memory)throw Halt("barrier clone resource");
  CutHandle cut(A,hits,nh,memory-U(payload),seconds,0);CopyIndex C=old;U w=0,k=0,p=0;W merged=0;U rm=0,rc=0;double tcut=elapsed(start);
  for(U i=0;i<N;i++){
   checktime(start,seconds);while(k<nh&&hits[k]<=i)++k;U r=k<nh?U(hits[k])-i:UINT64_MAX;U len=old.row(i),z=std::min(len,r);C.off[i]=w;
   for(U l=1;l<=z;l++){
    U v=old.get(i,l);if(l==r&&r<old.K){U q=cut.strict(i,r,p);v=checked(W(v)+q);merged+=q;if(v>UINT32_MAX)throw Halt("barrier inclusive count width");}C.counts[w++]=UI(v);
   }
   rm+=len-z;if(r!=UINT64_MAX&&r<=N-i&&old.censor[i]){C.censor[i]=0;rc++;}
  }
  C.off[N]=w;C.counts.resize(w);C.nz=w;auto H=A.head(ns,n);Combined V(A.raw,A.inv,C,H,A.a,A.b);auto u=Clock::now();auto z=V.score(ga,gb,start,seconds);R q=feeR(divideR(z.raw,A.baseline.raw),fee);*out={z.raw,q,z.complete,z.tail,sign(q),0,z.terms,z.ring,elapsed(start)};*stats={nh,old.nz,w,checked(merged),rm,rc,U(payload),cut.st.named_peak,tcut,elapsed(u),elapsed(start)};return 0;
 }catch(...){return 2;}
}
