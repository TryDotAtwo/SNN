"""Root actual TRAIN structural role preflight.
No DGR counterpart query, no learned/validation claim. The source-measured
cost/upper Pareto priority is only an ordering, not semantic exclusion.
Private selected graph/query packet only. Source/aggregate publication.
"""
import argparse,hashlib,json,math,os,resource
from pathlib import Path
from time import perf_counter
from collections import Counter,defaultdict
from fractions import Fraction
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger
from phase134_public_tape import FrozenPublicTape,NativePrefix
from phase134_public_postings import FrozenPostings
from phase134_next_hist import NextHist
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical
from role_old_law import ObservedSource
from role_source_acquire import GuardAtlas,proposals,role_floor
from pst_memory_bridge import FIELDS,Guard
from pst_structured_memory_model import guard_wire
from role_chain_preflight import ChainRank,PrivateStore
T0=perf_counter()
def priority_guards(A,S,W,threshold):
 """Actual equality-gate scopes, not supplied role labels. Measured
 occurrence count proxy and rigorous top-two all-rate upper minus
 mandatory fee; Pareto only prioritizes. Remaining source guards
 still available in generator lattice."""
 D=[];stats=Counter();t=perf_counter();scale=S.scale
 for k,f in enumerate(FIELDS):
  V={getattr(e,f)for e in A.E}
  if len(V)<=1:continue
  C=defaultdict(Counter)
  for i,e in enumerate(A.E):
   C[getattr(e,f)].update(dict(A.atom_hist(i)))
   W.charge(1,A.records+len(C),'actual observed field guard priority')
  for v,H in C.items():
   n=sum(H.values());g=Guard(((k,v),));u=(sum(sorted(H.values(),reverse=True)[:2])-8*role_floor(S.old_cp,g))*scale
   stats['actual_field_guards']+=1
   if u>threshold:D.append((n,u,guard_wire(g),g))
   else:stats['single_field_upper_excluded']+=1
  del C
 # Per scope count, descending upper. Non-frontier priority
 # deferred; all future observations and grammar descendants intact.
 D.sort(key=lambda z:(z[0],-z[1],z[2]));front=[];hi=threshold
 for n,u,_,g in D:
  if u>hi:front.append(g);hi=u
 stats.update(priority_candidates=len(D),priority_frontier=len(front),priority_deferred=len(D)-len(front))
 return tuple(front),dict(stats,priority_seconds=perf_counter()-t)
def tick(x,scale):
 q=Fraction(x)*scale;return (q.numerator+q.denominator-1)//q.denominator
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','tape','postings','hist','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--disk-limit',type=int,required=True)
 a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));phys=Physical(a.as_limit,'as');raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();out=Path(a.out);rout=out.with_suffix('.json')
 if rout.exists():raise FileExistsError('actual prequery aggregate exists')
 # Exact incumbent directed upper from verified report; CLI receipt
 # normalized to the actual verified source/old identity and ticks.
 J=json.loads(Path(a.incumbent_receipt).read_text())
 if J['source']!=I or J['old_cp_sha256']!=hashlib.sha256(old).hexdigest():raise ValueError('actual threshold source identity')
 deadline=T0+a.seconds;W=Work(math.inf,math.inf,deadline-perf_counter());stats=Counter();store=PrivateStore(out,a.disk_limit);P0={};stage={};largest=None;status='not started';S=None
 try:
  t=perf_counter()
  with FrozenLedger(a.ledger,old,raw,O)as L:
   with FrozenPublicTape(a.tape,old,raw,O,W)as T:
    S=ObservedSource.from_packet(T,old,W,L.bits,phys,L,NativePrefix(L));threshold=tick(Fraction(J['verified']['paid_upper'],1<<J['bits']),S.scale);S.A={}
    with FrozenPostings(a.postings,T,W,S.fixed)as P:
     with NextHist(a.hist,T,P,W,phys)as H:
      P.next_hist=H.next_hist
      stage['shared_binding_seconds']=perf_counter()-t
      # Named count based on available payload width, not a claim
      # that Python overhead is 8B. Hard AS / refusal authoritative.
      graph_records=max(0,(a.as_limit-phys.extent())//8)
      stage['named_graph_record_cap']=graph_records
      A=GuardAtlas(S,P,W,H.records);front,P0=priority_guards(A,S,W,threshold)
      H0=ChainRank(phys);status='actual structural offers'
      kwargs=dict(threshold_ticks=threshold,cp_cap=len(old)+max(0,(S.raw_upper-1)//(8*S.scale)),graph_records=graph_records,rank_records=graph_records,histogram_records=H.records,capture_bytes=max(0,a.as_limit-phys.extent()),seed_guards=front,seed_only=False,content=True,status=stats,rank_hook=H0)
      # Single actual proposal pass. Root owns subsequent selected
      # counterpart requests; no repeated DGR/leaf/posting scans.
      import inspect
      if 'atlas' in inspect.signature(proposals).parameters:kwargs['atlas']=A
      else:del A
      for offer in proposals(S,P,W,**kwargs):
       stats['source_surviving_offers']+=1
       largest=offer.upper_ticks if largest is None else max(largest,offer.upper_ticks)
       q=H0.get(offer.graph,offer.model)
       if q is None:stats['query_scope_deferred']+=1;continue
       # A complete causal proof scope. Zero support would have
       # failed strict paid threshold. Plan chooses smallest feasible
       # actual frontier queries, no unknown score called a gain.
       if not q[0]:stats['empty_complete_query_scope']+=1;continue
       try:store.offer(offer,q[0],q[1])
       except Refused:stats['private_plan_deferred']+=1;status='resource partial: private plan disk contract';break
       stats['planned_offers']+=1
       print(json.dumps(dict(event='actual complete source query plan',planned=stats['planned_offers'],roles=offer.meta['roles'],calls=offer.meta['calls'],upper_bits=offer.upper_ticks/S.scale,fee_bytes=offer.model.payload_bytes,query_count=len(q[0]),query_exact=q[1],elapsed=perf_counter()-T0),sort_keys=True),flush=True)
       # Return first complete admission for actual next evidence.
       # Unvisited scopes are deferred, not rejected. A subsequent
       # query result can change the research decision; no arbitrary
       # exhaustive sweep before the first observed likelihood.
       status='first complete structural query plan; other offers unvisited/deferred'
       break
      else:status='finite generator ended; deferred scopes/branches not globally excluded'
 except (Refused,MemoryError,TimeoutError)as e:status='resource partial: '+str(e)
 finally:
  try:store.finish(I,old,L.bits if 'L'in locals()else J['bits'],stats)
  except Exception as e:status+='; private finish failed '+type(e).__name__
 R=dict(scope='TRAIN source-only structural priority and exact complete query plans, no paired probability query or paid acceptance; other source structures unresolved',source=I,old_sha256=hashlib.sha256(old).hexdigest(),old_bytes=len(old),incumbent_paid_upper_bits=J['verified']['paid_upper']/(1<<J['bits']),status=status,priority=P0,stages=stage,counts=dict(stats),max_surviving_upper_ticks=largest,private_graphs=len(store.graphs),private_offers=len(store.offers),private_plan_bytes=store.used,named_work=W.n,peak_named_records=W.peak,work_by_kind=dict(W.stats),full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 rout.write_text(json.dumps(R,indent=2)+'\n');print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
