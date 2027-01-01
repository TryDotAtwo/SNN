"""Compare actual causal source/query address overlap, input-only.
Use actual earlier learned query-side operation definitions rather than
assuming source transformations apply unchanged to observed query.
"""
import json,base64,pickle,hashlib,sys,time,resource
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema,Route,Port
from dynamic_clause_memory import Ref
from recurrent_raw_context import events,acquire,local_patterns
from joint_latent_parse import Limits,Refused
from latent_rule_provenance import Arena
def report(S,T):
 n=0;shared=0;frames=0;all_q=0;nodes=0;rep=0;C=Counter()
 for V in T:
  P=set();Q=set();F=set()
  for e in V:
   R=S.routes[e.route];A=tuple((p.namespace,w)for p,w in zip(R.ports,e.values));C[e.route]+=1
   for x in A:rep+=x in F;F.add(x)
   (Q if R.field else P).update(A)
  k=len(P&Q);shared+=k;frames+=bool(k);all_q+=len(Q);nodes+=len(F)
 return dict(frames=len(T),frames_with_source_query_address_overlap=frames,distinct_shared_addresses=shared,distinct_query_addresses=all_q,distinct_frame_addresses=nodes,repeated_address_occurrences=rep,events=sum(C.values()),event_counts={str(k):v for k,v in sorted(C.items())},schema_bytes=len(S.wire()),ports_per_route=[len(r.ports)for r in S.routes])
def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base,bank,G,D,w,pp,g,src=load();L=Limits(sys.maxsize,records,sec);A=Arena(L)
 raw,old,source,T0=pickle.loads(Path('phase279_recurrent_event_tape.private.bin').read_bytes());assert old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(inp.read_bytes()).hexdigest() and len(T0)==len(X);S0=Schema.read(raw,G,bank);B=report(S0,T0);del T0
 qops=tuple(i for i in range(len(bank.ops))if i not in src and bank.ops[i].arity==1);R={0:src,1:qops};S=Schema(G,bank,2,tuple(Route(j,k,tuple(dict.fromkeys((Port(Ref.completed(0,1)),)+tuple(Port(Ref.call(i,Ref.completed(0,1)))for i in R[j]))))for j in (0,1)for k in range(len(G.templates))));T=[];O=None;reason=None
 try:
  for s,q in X:
   V=tuple(events(S,((0,s),(1,q)),L));A.add(1+sum(2+len(e.values)+sum(len(v)for v in e.values)for e in V));T.append(V)
  P=report(S,T)
  # This only proposes the more expressive query-bound memory interface.
  # No answer-based choice, no inferred quality from address overlap.
  if P['distinct_shared_addresses']>B['distinct_shared_addresses']:
   Path('phase280_recurrent_event_tape.private.bin').write_bytes(pickle.dumps((S.wire(),old,source,tuple(T)),protocol=5));O=acquire(S,T,L,L.cells-L.live);Path('phase280_recurrent_offers.private.bin').write_bytes(pickle.dumps(O,protocol=5))
 except (Refused,MemoryError)as e:reason=str(e);P=report(S,T)
 finally:A.close()
 return dict(scope='actual prior TRAIN raw inputs only, source/shared vs actual previously learned query-side Ref providers, address overlap is decision geometry not reasoning quality',baseline=B,query_specific=P,query_ops=qops,proposed_new_geometry=O is not None,operation_offers=len(O)if O is not None else None,offers_by_kind=dict(Counter(x.kind for x in O))if O else {},complete=len(T)==len(X)and reason is None,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase280_recurrent_representation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
