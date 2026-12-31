"""Single budgeted exact support-learning attempt; TRAIN only. No heldout."""
from functional_support_learner import *
import json,resource,time
P=[]
with open('cogs_official_train.tsv',encoding='utf-8')as f:
 for l in f:
  x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
assert len(P)==24155
t=time.perf_counter()
M,R,_=fit_pairs(P,120,use_forced=False)
w=wire_model(M);Q=read_model(w);assert wire_model(Q)==w
# Winner control for all represented lengths, no output from unrepresented lengths.
assert all(decode_model(Q,x)==y for x,y in P if len(x)in Q)
d=dict(rows=len(P),complete_rows=sum(len(x)in Q for x,y in P),group_reports={k:{a:b for a,b in v.items()if a!='per_column'}for k,v in R.items()},wire=len(w),model_groups=len(M),seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,domain='TRAIN only')
print(json.dumps(d,indent=2))
