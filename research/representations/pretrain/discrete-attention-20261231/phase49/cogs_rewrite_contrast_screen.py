"""TRAIN-only direct observational contrast screen, not a full translation fit."""
from all_use_rewrite_learner import *
import json,resource,time
P=[]
with open('cogs_official_train.tsv',encoding='utf-8')as f:
 for l in f:
  x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
assert len(P)==24155
start=time.perf_counter();R,n=source_contrasts(P)
t_index=time.perf_counter()-start
# Reuse is the declared question: an edge observed in >=2 distinct raw contexts.
M=[(k,v)for k,v in R.items()if len(v)>1]
total=sum(len(v)for _,v in M);out=[]
for k,V in sorted(M,key=lambda p:(-len(p[1]),p[0])):
 if time.perf_counter()-start>=60:break
 S=intersect(V);q=dict(contexts=len(V),status='unidentified'if S is None else'inconsistent'if not S else'compatible',candidates=None if S is None else len(S))
 if S:
  # Shared rule cost over all existing raw edit contexts. No prediction claim.
  best=min(S,key=lambda t:(len(rule_code(*t)),rule_code(*t)))
  q['rule_bytes']=len(rule_code(*best));q['changed_pairs']=sum(y!=z for y,z in V)
 out.append(q)
from collections import Counter
A=Counter(q['status']for q in out);B=Counter()
for q in out:B[q['status']]+=q['contexts']
print(json.dumps(dict(source_rows=len(P),source_context_classes=n,raw_star_edges=len(R),repeated_edges=len(M),repeated_contexts=total,evaluated_edges=len(out),evaluated_contexts=sum(q['contexts']for q in out),edge_status=A,context_status=B,unique_edges=sum(q['candidates']==1 for q in out),index_seconds=t_index,total_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='TRAIN only; star edges; no heldout or prediction',results=out),indent=2))
