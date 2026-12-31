"""One prospectively selected TRAIN-only delimiter chart; no test/GEN."""
import json,resource,time
from learned_output_coordinates import split,encode,read,decode
from functional_support_learner import fit_pairs
B=json.load(open('complete_delimiter_bounds_cogs.json'));d,lb=min(B['bounds'],key=lambda z:(z[1],z[0]))
P=[]
with open('cogs_official_train.tsv',encoding='utf-8')as f:
 for l in f:
  x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
assert len(P)==24155
t=time.perf_counter();Q=[(x,split(y,d))for x,y in P]
M,R,_=fit_pairs(Q,120,use_forced=True);W=encode((d,M));H=read(W)
assert encode(H)==W and all(decode(H,x)==y for x,y in P if len(x)in M)
print(json.dumps(dict(delimiter=d,global_value_lower_bound=lb,source_rows=len(P),complete_rows=sum(len(x)in M for x,y in P),groups=len(M),wire=len(W),seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,group_reports={k:{a:b for a,b in v.items()if a!='per_column'}for k,v in R.items()},scope='TRAIN only'),indent=2))
