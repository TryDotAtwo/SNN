"""Actual TRAIN input-only chronological recurrent event acquisition.
No observed answer in provider construction. Private tape not published.
"""
import json,base64,hashlib,pickle,sys,time,resource
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema,Route,Port
from dynamic_clause_memory import Ref
from recurrent_raw_context import events,acquire,local_patterns
from joint_latent_parse import Limits,Refused
from latent_rule_provenance import Arena
def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,inp.open()));base,bank,G,D,w,pp,g,src=load();L=Limits(sys.maxsize,records,sec);A=Arena(L);S=Schema(G,bank,2,tuple(Route(j,k,tuple(dict.fromkeys((Port(Ref.completed(0,1)),)+tuple(Port(Ref.call(i,Ref.completed(0,1)))for i in src))))for j in (0,1)for k in range(len(G.templates))));T=[];counts=Counter();repeat=0;nodes=0;max_events=0;O=None;reason=None
 try:
  for s,q in X:
   V=tuple(events(S,((0,s),(1,q)),L));A.add(1+sum(2+len(e.values)+sum(len(v)for v in e.values)for e in V));T.append(V);max_events=max(max_events,len(V));F=set()
   for e in V:
    counts[e.route]+=1
    for p,v in zip(S.routes[e.route].ports,e.values):
     k=p.namespace,v;repeat+=k in F;F.add(k)
   nodes+=len(F)
  # Keep actual chronological input-only stream once for owner learner.
  out=pickle.dumps((S.wire(),hashlib.sha256(base).hexdigest(),hashlib.sha256(inp.read_bytes()).hexdigest(),tuple(T)),protocol=5);Path('phase279_recurrent_event_tape.private.bin').write_bytes(out)
  O=acquire(S,T,L,L.cells-L.live);Path('phase279_recurrent_offers.private.bin').write_bytes(pickle.dumps(O,protocol=5))
 except (Refused,MemoryError)as e:reason=str(e)
 finally:A.close()
 return dict(scope='actual TRAIN input-only source and observed query canonical chronological event stream, all actual declared template routes, prior source-trained unary operations plus raw completed span; structural proposals do not see answers',frames=len(T),complete=len(T)==len(X)and O is not None,actual_routes=len(S.routes),ports_per_route=[len(r.ports)for r in S.routes],event_counts_by_route={str(k):v for k,v in sorted(counts.items())},events=sum(counts.values()),max_events=max_events,raw_address_occurrences=repeat+nodes,distinct_frame_addresses=nodes,repeated_address_occurrences=repeat,initial_local_patterns=len(local_patterns(S)),operation_offers=len(O)if O is not None else None,offers_by_kind=dict(Counter(x.kind for x in O))if O else {},reason=reason,named=L.receipt(),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase279_recurrent_event_acquire.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
