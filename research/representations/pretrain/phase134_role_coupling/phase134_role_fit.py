"""Actual tied role coefficient learning on the already acquired pair packet.
One directed compact count, whole physical CP candidates, actual forest
score for best Jensen offer per distinct code fee. No heldout or query.
"""
import argparse,hashlib,json,resource,math
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from role_chain_score import Manifest,Means,compact_counts,score
from phase134_role_bound import PairPacket,sha
from latent_role_program import Limits,Model
from role_source_acquire import fit_from_counts
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','incumbent-receipt','bound','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());bound=json.loads(Path(a.bound).read_text());out=Path(a.out);stats=[];best=None
 if J['source']!=I or J['old_cp_sha256']!=sha(old)or bound['source']!=I or bound['old_sha256']!=sha(old)or bound['offer_index']!=a.offer:raise ValueError('actual same incumbent/role bound source')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,static,latest=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L);scale=1<<L.bits;threshold=F(J['verified']['paid_upper'],1<<J['bits']);thr=-(-threshold.numerator*scale//threshold.denominator)
   if bound['latest']['paid_upper_ticks']<=thr:raise Refused('actual all-rate upper cannot beat strict incumbent')
   t=perf_counter();m=Means(G,M,L,P,certificate_model=M,query=Q);N,D0,D1=compact_counts(G,M,m,W,L.bits,phys);counts_seconds=perf_counter()-t
   t=perf_counter();offers=fit_from_counts(M,N,D0,D1,W,L.bits,L.bits,cp_cap=len(old)+max(0,(L.raw_upper-1)//(8*scale)));fit_seconds=perf_counter()-t
   # Same direction Jenson lower candidates near source conditional
   # contrast. Keep best lower within each actual incremental fee;
   # other rational rates are deferred, not excluded. Full exact
   # forest objective may differ from the neutral Jensen proposal.
   chosen={}
   for v,c in offers:
    z=c.wire();fee=c.payload_bytes
    if fee not in chosen:chosen[fee]=(v,c,z)
   # Integer budget from actual remaining address-space and maximum
   # simultaneous role-message count. Named forecast, hard AS authority.
   limb=max(1,(a.as_limit-phys.extent())*8//(2*G.N+1))
   lim=Limits(len(raw),G.N,G.N,2*G.N,limb,W)
   for v,c,z in sorted(chosen.values(),key=lambda q:(-q[0],q[1].payload_bytes)):
    t=perf_counter();mm=Means(G,c,L,P,certificate_model=M,query=Q)
    try:r=score(G,c,mm,lim,W,L.bits,phys)
    except Refused as e:stats.append(dict(status='resource partial',fee=c.payload_bytes,jensen_paid_lower=v,reason=str(e)));break
    r.update(status='actual directed full compact source score',jensen_paid_lower=v,score_seconds=perf_counter()-t,cp_sha256=sha(z),cp_bytes=len(z))
    stats.append(r)
    if r['paid_lower'] is not None and (best is None or r['paid_lower']>best[0]['paid_lower']):best=(r,z)
    if r['paid_lower'] is not None and r['paid_lower']>thr:
     # Actual candidate for distinct decoded source rebind verification.
     # Not yet accept until independent final check.
     break
   b=best[0] if best else None
   if best:atomic_bytes(str(out)+'.proposal.private.bin',best[1])
   data=dict(source=I,old_sha256=sha(old),role_plan_offer=a.offer,bits=L.bits,incumbent_paid_upper_ticks=thr,calls=N,directed_neutral_contrast_ticks=[int(D0*scale),int(D1*scale)],candidate_count=len(offers),fee_classes=len(chosen),scored=len([r for r in stats if r['status'].startswith('actual')]),counts_seconds=counts_seconds,fit_seconds=fit_seconds,limb_budget_bits=limb,results=stats,best=b,strict_improvement_requires_independent_rebind=bool(b and b['paid_lower']>thr),scope='finite source Jensen-offered rational coefficient candidates, one per actual fee class max Jensen; remaining rates not excluded; decoded schedule verification pending if strict improvement',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(data,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in data.items()if k!='results'},sort_keys=True),flush=True)
if __name__=='__main__':main()
