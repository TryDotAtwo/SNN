"""Actual decoded learned operation outputs and same-frame source/query
binding coverage. Aggregates only; no answer, raw outputs or TEST."""
import json,base64,time,resource
from pathlib import Path
from collections import Counter
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,blocks
from causal_span_binding import encode

t=time.perf_counter();_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;B=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);N=len(B.ops);A=[Counter()for _ in range(N)];C=Counter();frames=0
for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
 s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));S,_=blocks(G,s);_,seg,_=encode(s,q);Q=tuple(q[x.start:x.end]for x in seg if x.kind);V=[Counter(B.apply(i,(b,))for b in S)for i in range(N)];Qcontexts=[];p=0
 for b,d in G.blocks(q,True):
  x=p+len(b)
  if d:x+=len(G.tok.words[G.query_delims[d-1]])
  Qcontexts.append(q[p:x]);p=x
 assert p==len(q)
 U=[set(B.apply(i,(b,))for b in Qcontexts)for i in range(N)];T=[B.apply(i,(q,))for i in range(N)]
 for i in range(N):
  A[i]['source_values']+=sum(V[i].values());A[i]['source_nonempty_values']+=sum(n for w,n in V[i].items()if w);A[i]['source_distinct_per_frame']+=len(V[i]);A[i]['source_repeated_values']+=sum(n for n in V[i].values()if n>1)
  A[i]['query_copy_groups_source_match']+=sum(w in V[i]for w in Q);A[i]['query_copy_groups_same_op_query_block_match']+=sum(w in V[i]and w in U[i]for w in Q);A[i]['query_copy_groups_same_op_full_query_match']+=sum(w in V[i]and w==T[i]for w in Q)
 for w in Q:
  k=sum(w in v for v in V);C['groups']+=1;C['source_coverage']+=bool(k);C['source_multi_operation_match']+=k>1;C['source_total_matching_operation_block_occurrences']+=sum(v.get(w,0)for v in V);C['query_block_same_operation_coverage']+=any(w in V[i]and w in U[i]for i in range(N));C['query_full_same_operation_coverage']+=any(w in V[i]and w==T[i]for i in range(N))
 frames+=1
out=dict(scope='actual decoded learned operator aggregate binding geometry, same TRAIN input only, no answer/TEST',frames=frames,operations=N,coverage=dict(C),per_operation=[dict(x)for x in A],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase218_learned_operation_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
