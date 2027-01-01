"""Actual granularity of query copy witness compatibility:
completed source block, block+delimiter, and complete earlier field.
No answer, no semantic model fitting."""
import json,base64,time,resource
from pathlib import Path
from collections import Counter
from phase194_joint_local import read_jml
from causal_span_binding import encode
from span_binding_acquire import copy_occurrences
t=time.perf_counter();_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;C=Counter();N=0;roles=Counter()
for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
 s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));_,S,_=encode(s,q);A=[];B=[];p=0
 for b,d in G.blocks(s,False):
  k,_=G.parse(b);x=p+len(b);A.append(((k,),p,x));p=x
  if d:p+=len(G.tok.words[G.source_delims[d-1]])
  B.append(((k,d),x-len(b),p))
 assert p==len(s)
 for name,contexts in (('field',None),('block',A),('block_with_terminator',B)):
  O=tuple(copy_occurrences(s,q,S,N,contexts=contexts));K={o.group for o in O};C[name+'_groups']+=len(K);C[name+'_occurrences']+=len(O);C[name+'_full_context']+=sum(o.start==0 and o.end==len(o.context)for o in O)
  if name=='block':roles.update(o.route for o in O)
 C['total_selected_groups']+=sum(x.kind for x in S);N+=1
out=dict(scope='actual source-only granularity of all-compatible dynamic span witnesses; no answer/TEST',frames=N,coverage=dict(C),compatible_block_route_count=len(roles),block_route_occurrence_histogram=sorted(roles.values()),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase215_block_binding_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
