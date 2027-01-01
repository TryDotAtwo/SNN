"""Actual exact support projection geometry for the admitted causal graph."""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from fractions import Fraction
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from phase134_role_bound import PairPacket,sha
from role_chain_score import Manifest,Means
from forest_conditional_bernstein import observed_forest
from latent_support_projection import directed_support,forest_geometry
from predictive_state_operations import Work
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds)
 with FrozenLedger(a.ledger,old,raw,O)as L:
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,st,_=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L);m=Means(G,M,L,P,certificate_model=M,query=Q)
   A,parents,scope=observed_forest(G,M,Q,W);domains=[];neutral=0;ambiguous=0
   for i in A:
    l,h=m.get(i);domains.append(directed_support(((1+l,1+h),(1-h,1-l))));neutral+=l==h==0;ambiguous+=len(domains[-1].states)>1 and not l==h==0
   result=forest_geometry(parents,domains);result.update(neutral_roles=neutral,ambiguous_informative_roles=ambiguous)
   R=dict(source=I,old_sha256=sha(old),offer_index=a.offer,scope=scope,projection=result,mean_stats=dict(m.stats),full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
