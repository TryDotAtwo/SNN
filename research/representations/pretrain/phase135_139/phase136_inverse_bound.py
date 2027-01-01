"""Actual new causal binding all-conditional-table gate; reuse old pairs.
Unknown newly relevant roles use target-only boxes in UPPER only.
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
 for k in ('raw','meta','base','ledger','old-plan','new-plan','pairs','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--old-offer',type=int,required=True);p.add_argument('--new-offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());out=Path(a.out)
 if J['source']!=I or J['old_cp_sha256']!=sha(old):raise ValueError('actual same incumbent')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  if J['bits']!=L.bits:raise ValueError('actual same source precision')
  D=Manifest(a.old_plan,old,raw,O,L.bits);X,M,st,_=D.offer(a.old_offer);D1=Manifest(a.new_plan,old,raw,O,L.bits);X1,M1,st1,_=D1.offer(a.new_offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q,D1.graph(X1,W)as G1,D1.queries(X1,G1,M1,W)as Q1:
   if tuple(G.pos)!=tuple(G1.pos)or M.roles[0].pair!=M1.roles[0].pair or M.roles[0].strength!=M1.roles[0].strength or M.roles[0].guard!=M1.roles[0].guard:raise ValueError('actual shared pair/role occurrence support')
   P=PairPacket(a.pairs,a.old_plan,a.old_offer,M,G,Q,L);m=Means(G1,M1,L,P,query=None,unknown=True)
   rc=(a.as_limit-phys.extent())//8;state='complete';why=None;B=None
   try:B=upper(G1,M1,m,Q,W,L.bits,2,lambda i,s:0 if s==1 else 1,rc,phys,allow_missing=True)
   except (Refused,MemoryError)as e:state='resource partial';why=str(e)
   fee=min_fee(M1,L.bits);lo=J['verified']['paid_lower'];hi=J['verified']['paid_upper']
   if B is not None:B.update(min_nonzero_fee_ticks=fee,paid_upper_ticks=B['raw_upper_ticks']-fee,strictly_below_incumbent_lower=B['raw_upper_ticks']-fee<lo,not_excluded_by_incumbent_upper=B['raw_upper_ticks']-fee>hi)
   R=dict(source=I,old_sha256=sha(old),old_offer_index=a.old_offer,new_offer_index=a.new_offer,bits=L.bits,incumbent_lower_ticks=lo,incumbent_upper_ticks=hi,status=state,reason=why,bound=B,mean_stats=dict(m.stats),named_record_cap=rc,named_work=W.n,scope='all proper tied one-parent conditional tables on newly source-proposed inverse graph, same causal role clock, unchanged fair roots; actual new missing mean upper if any; other context/argument structures unresolved',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
