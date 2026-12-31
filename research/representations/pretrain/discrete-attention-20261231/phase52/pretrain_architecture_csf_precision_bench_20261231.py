from pretrain_architecture_csf_precision_20261231 import *
from pathlib import Path
from time import perf_counter
from json import dumps
from resource import getrusage,RUSAGE_SELF
import hashlib
cp=Path('causal_squared_source_model.bin').read_bytes();t0=perf_counter();G=csf_graph(cp);assert G['status']=='exact'
R=optimize(G,cp,len(cp));elapsed=perf_counter()-t0
# Compact full frontier archive avoids huge per-length rational lists.
def js(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,bytes):return x.hex()
    raise TypeError(type(x))
D=[]
for z in range(5):
    A=[a for a in R['frontier']if a['bits']<=z]
    if not A:continue
    a=min(A,key=lambda x:(-x['d'],x['bytes'],x['bits']));v=dict(a)
    if a['format']=='CQ1':
        T,Q=decode(a['wire']);u=all_use(G['F'],G['p'],a['partition'],Q)
        v['all_use']={'negative_cycle':u['negative_cycle'],'all_length_lower':u['all_length_lower']}
        v['effect']=effect_cover(G,a)
        v['public_semiring_map']=public_read_map(a['partition'],tuple(s[0]for s in G['S']))
        v['sharp_power']=sharp_power(G,a)
    D.append(v)
for a in R['frontier']:verify_candidate(G,a)
assert D[3]['sharp_power']['status']=='exact_all_lengths'and D[3]['public_semiring_map']is not None
assert D[4]['all_use']['all_length_lower']==1
print(dumps(dict(original_bytes=len(cp),original_sha=hashlib.sha256(cp).hexdigest(),states=len(G['S']),finite_bound=G['finite_bound'],
  exact_min_states=max(exact_partition(G['F'],G['p']))+1,partitions=R['partitions'],closures=R['closures'],status=R['status'],stats=R['stats'],
  frontier=[(a['bits'],a['bytes'],a['states'],a['d'],a['layout'])for a in R['frontier']],max_coverage_by_bits=D,
  fit_seconds=elapsed,total_seconds=perf_counter()-t0,maxrss_kib=getrusage(RUSAGE_SELF).ru_maxrss),default=js))
