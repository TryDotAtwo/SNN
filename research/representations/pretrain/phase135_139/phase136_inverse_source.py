"""Actual shared source rebind + source-induced inverse causal argument keys."""
import argparse,json,math,resource,struct
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from phase134_public_tape import FrozenPublicTape,NativePrefix
from phase134_public_postings import FrozenPostings
from phase134_next_hist import NextHist
from predictive_state_operations import Work,Refused
from pst_structured_memory_fit import Physical
from role_old_law import ObservedSource
from role_chain_score import Manifest
from phase134_role_bound import PairPacket,sha
from role_source_acquire_v2 import GuardAtlas,Scope,Graph
from role_context_evidence import MeanPack
from inverse_role_source import proposals
from role_chain_preflight import ChainRank,PrivateStore
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','tape','postings','hist','plan','pairs','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--disk-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');J=json.loads(Path(a.incumbent_receipt).read_text());out=Path(a.out);state='pending';status={};actual=[];T0R={}
 if J['source']!=I or J['old_cp_sha256']!=sha(old):raise ValueError('actual same incumbent source')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  if L.bits!=J['bits']:raise ValueError('actual same score precision')
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,static,latest=D.offer(a.offer);store=PrivateStore(out,a.disk_limit)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P0=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L)
   with FrozenPublicTape(a.tape,old,raw,O,W)as T:
    S=ObservedSource.from_packet(T,old,W,L.bits,phys,L,NativePrefix(L));S.A={}
    with FrozenPostings(a.postings,T,W,S.fixed)as P:
     with NextHist(a.hist,T,P,W,phys)as H:
      P.next_hist=H.next_hist;rc=(a.as_limit-phys.extent())//8;A=GuardAtlas(S,P,W,H.records);R=M.roles[0];sel=R.call.selectors[0];w=R.writer;t=perf_counter()
      Z=Scope(A,R.guard,A.atoms(R.guard),W,rc,max(0,a.as_limit-phys.extent()))
      if w.key.content or sel.key.content:Z.content()
      G0=Graph(Z,w.key,w.previous,sel.previous,sel.all_handles,W,rc,reader_key=sel.key)
      if tuple(Z.pos)!=tuple(G.pos)or tuple(G0.parent)!=tuple(G.parent)or tuple(G0.chain)!=tuple(G.chain):raise AssertionError('actual decoded old source graph rebind mismatch')
      T0R=dict(roles=Z.N,calls=G0.called,route=Z.route,fields=len(Z.fields),rebind_seconds=perf_counter()-t)
      t=perf_counter();means=MeanPack(G0,R.pair,P0,W,rc);T0R.update(paired_covered=means.covered,paired_unqueried=means.unknown,mean_seconds=perf_counter()-t)
      K=ChainRank(phys);state='inverse proposals'
      for O0 in proposals(G0,R.pair,W,threshold_ticks=J['verified']['paid_lower'],cp_cap=len(old)+max(0,(L.raw_upper-1)//(8*(1<<L.bits))),records=rc,status=status,tight=True,means=means):
       B=K(O0.graph,O0.model,W,L.bits,rc);q=K.get(O0.graph,O0.model)
       # Original no-coupled omission certificate never inherited;
       # exact newly required counterpart support recomputed.
       info=dict(roles=Z.N,calls=O0.graph.called,upper_ticks=O0.upper_ticks,fee=O0.model.payload_bytes,new_support_complete=q is not None)
       if q is not None:
        need=sum(not means.grid(i)[2]for i in q[0]);info.update(required_queries=len(q[0]),additional_queries=need)
        if min(O0.upper_ticks,B['raw_upper']-8*O0.model.payload_bytes*(1<<L.bits))>J['verified']['paid_upper']:
         # PrivateStore expects latest=matched same-key fallback.
         from types import SimpleNamespace
         offer=SimpleNamespace(graph=O0.graph,model=O0.model,static=O0.static,latest=O0.base,upper_ticks=O0.upper_ticks,meta=O0.meta)
         store.offer(offer,q[0],q[1]);actual.append(info);state='first inverse source plan; others deferred';break
       actual.append(info)
      else:state='finite inverse proposal generator ended; other structures unresolved'
  store.finish(I,old,L.bits,status)
  R0=dict(source=I,old_sha256=sha(old),offer_index=a.offer,bits=L.bits,incumbent_lower_ticks=J['verified']['paid_lower'],status=state,rebind=T0R,inverse_aggregate=status,offers=actual,private_plans=len(store.offers),private_bytes=store.used,scope='same actual source role clock, inverse aligned key refinement with paired directed demand evidence; not global variable-arity exclusion; no new counterpart query',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R0,indent=2)+'\n').encode());print(json.dumps(R0,sort_keys=True),flush=True)
if __name__=='__main__':main()
