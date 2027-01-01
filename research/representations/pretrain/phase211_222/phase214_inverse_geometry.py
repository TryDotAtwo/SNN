"""Actual input-only inverse binding witness geometry and shared extractor
offers. No answer, no ontology. Each group retains every compatible
source capture occurrence; actual span-code price, not hidden index."""
import json,base64,time,resource,sys
from pathlib import Path
from collections import Counter
from phase194_joint_local import read_jml
from role_capture_ppm import captures
from causal_span_binding import encode
from span_binding_acquire import copy_occurrences,position_offers,InverseIndex,operation_wire
from learned_span_operations import Position,Operation,Route,SpanBank
from causal_native_package import Reader,finish
from predictive_state_operations import Work,Refused

t=time.perf_counter();sec=float(sys.argv[1]);rec=int(sys.argv[2]);W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;anchors={a for T in G.templates for a in T.anchors if a};O=[];groups=set();full=0;selected=0;frames=0;reason=None
try:
 for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
  s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));_,S,_=encode(s,q);C=tuple((r,a,b)for r,ns,v,a,b in captures(G,s,0)if ns is not None);selected+=sum(x.kind for x in S)
  A=tuple(copy_occurrences(s,q,S,frames,contexts=C,W=W));O.extend(A);groups.update(o.group for o in A);full+=sum(1 for o in A if o.start==0 and o.end==len(o.context));frames+=1;W.charge(1,records=len(O)*10,kind='actual retained all-compatible source witness geometry')
except (Refused,MemoryError,RecursionError)as e:reason=str(e)
out=dict(scope='actual source-only inverse span witnesses, no answer or TEST; not semantic likelihood',frames=frames,selected_copy_groups=selected,capture_context_covered_groups=len(groups),compatible_capture_occurrences=len(O),whole_capture_occurrences=full,geometry_complete=frames==1000 and reason is None,reason=reason)
if out['geometry_complete']:
 try:
  V=InverseIndex(O,lambda o,k:position_offers(o,k,anchors,W,touching=False,runs=True),lambda p,w:p.resolve(w),W,rec)
  K=Counter();best={};offers=0
  for x in V.offers(operation_wire):
   offers+=1;R=Reader(x.wire);op=Operation.read(R);finish(R,op.wire());P=SpanBank(G,(op,),(Route(0,(),0),));w=P.wire();assert SpanBank.read(w,G).wire()==w
   n=len(w);c=len(x.groups);K[n]=max(K[n],c)
   if n not in best or c>best[n]:best[n]=c
  out.update(offers=offers,offer_complete=True,inverse_records=V.rec,best_global_extractor_coverage=max(best.values(),default=0),pareto=[(n,c)for n,c in sorted(best.items())if c>max((v for m,v in best.items()if m<n),default=-1)])
 except (Refused,MemoryError,RecursionError)as e:out.update(offer_complete=False,offer_reason=str(e))
out['seconds']=time.perf_counter()-t;out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase214_inverse_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
