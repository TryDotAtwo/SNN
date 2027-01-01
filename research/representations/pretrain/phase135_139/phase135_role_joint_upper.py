"""Actual source joint conditional operator upper, same admitted forest.
No further counterparts where positive proper marginal proves neutrality.
"""
import argparse,json,math,resource
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from phase134_role_bound import PairPacket,sha
from role_chain_score import Manifest,Means
from forest_conditional_bernstein import upper,min_fee
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());out=Path(a.out)
 if J['source']!=I or J['old_cp_sha256']!=sha(old):raise ValueError('actual same incumbent')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  if J['bits']!=L.bits:raise ValueError('actual same directed source precision')
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,static,latest=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L)
   # Only retained informative means are evaluated after general
   # fair-root/neutral subtree proof. Certified omissions never
   # enter a retained informative role of this larger family.
   m=Means(G,M,L,P,certificate_model=M,query=Q)
   rc=(a.as_limit-phys.extent())//8
   B=None;state='complete';why=None
   try:B=upper(G,M,m,Q,W,L.bits,2,lambda i,s:0 if s==1 else 1,rc,phys)
   except (Refused,MemoryError)as e:state='resource partial';why=str(e)
   fee=min_fee(M,L.bits);lo=J['verified']['paid_lower'];hi=J['verified']['paid_upper']
   if B is not None:B.update(min_nonzero_fee_ticks=fee,paid_upper_ticks=B['raw_upper_ticks']-fee,
      strictly_below_incumbent_lower=B['raw_upper_ticks']-fee<lo,not_excluded_by_incumbent_upper=B['raw_upper_ticks']-fee>hi)
   R=dict(source=I,old_sha256=sha(old),offer_index=a.offer,bits=L.bits,incumbent_lower_ticks=lo,incumbent_upper_ticks=hi,status=state,reason=why,bound=B,mean_stats=dict(m.stats),named_record_cap=rc,named_work=W.n,work_by_kind=dict(W.stats),peak_named_records=W.peak,scope='all proper tied two-row conditional probability tables on same source forest, arbitrary table values; fair root remains unchanged; other operation/context/graph families unresolved; no new query or heldout',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
