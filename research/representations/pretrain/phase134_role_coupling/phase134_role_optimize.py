"""Actual same-paired-source all-rate latest monomial gate.
No additional old-law query; exact positive Bernstein coefficients.
"""
import argparse,hashlib,json,resource,math
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from role_chain_score import Manifest,Means
from phase134_role_bound import PairPacket,sha
from role_chain_optimize import optimize
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','incumbent-receipt','bound','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());B=json.loads(Path(a.bound).read_text());out=Path(a.out)
 if J['source']!=I or J['old_cp_sha256']!=sha(old)or B['source']!=I or B['old_sha256']!=sha(old)or B['offer_index']!=a.offer:raise ValueError('actual same incumbent and bound source')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,static,latest=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   if L.bits!=J['bits'] or L.bits!=B['bits'] or B['latest']['roles']!=G.N or B['latest']['calls']!=G.called or B['latest']['min_nonzero_fee_ticks']!=8*M.payload_bytes*(1<<L.bits):raise ValueError('actual same source bound geometry/precision/fee')
   P=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L);m=Means(G,M,L,P,certificate_model=M,query=Q);scale=1<<L.bits;lo=J['verified']['paid_lower'];hi=J['verified']['paid_upper'];head=a.as_limit-phys.extent()
   # Named integer/reference capacity, not full Python byte forecast;
   # hard address-space and deadline are authoritative.
   rc=max(1,head//8);progress=[]
   def improved(v,fee,n):
    progress.append(dict(paid_lower_ticks=v,fee_bytes=fee,processed=n))
    print(json.dumps(dict(event='actual new rate candidate paid lower',**progress[-1]),sort_keys=True),flush=True)
   R=optimize(G,M,m,W,L.bits,coefficient_records=rc,frontier_records=rc,incumbent_lower=lo,acceptance_upper=hi,cp_cap=len(old)+max(0,(L.raw_upper-1)//(8*scale)),physical=phys,global_paid_upper=B['latest']['paid_upper_ticks'],progress=improved)
   winner=R.pop('winner',None)
   if winner:
    c,l,h,fee=winner;z=c.wire();atomic_bytes(str(out)+'.proposal.private.bin',z);win=dict(cp_bytes=len(z),cp_sha256=sha(z),raw_lower_ticks=l,raw_upper_ticks=h,fee_ticks=fee,paid_lower_ticks=l-fee,paid_upper_ticks=h-fee,needs_independent_decoded_rebind=True)
   else:win=None
   Z=dict(source=I,old_sha256=sha(old),offer_index=a.offer,bits=L.bits,incumbent_lower_ticks=lo,incumbent_upper_ticks=hi,actual_role_records=G.N,actual_calls=G.called,mean_stats=dict(m.stats),named_coefficient_frontier_cap=rc,optimizer=R,winner=win,progress=progress,scope='continuous all-rate envelope for same frozen admitted latest pure monomial graph; complete only when no interval remains above known incumbent lower; other operations/graphs unresolved',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(Z,indent=2)+'\n').encode());print(json.dumps(Z,sort_keys=True),flush=True)
if __name__=='__main__':main()
