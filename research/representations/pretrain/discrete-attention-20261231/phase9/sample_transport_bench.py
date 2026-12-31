"""Frozen empirical WikiText readout; numerators and optimal k exact, reported means binary64."""
import time,hashlib,json,math
from collections import Counter,defaultdict
from functools import lru_cache
from pretrain_architecture_joint_salience_bench_20261231 import data
from joint_salience import baserows,hists
from sample_transport import exact_back,cache_cuts,cutstats
def run():
 tr,te=data(); B=baserows(tr); D=set([32,34,36,38,40,41,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,61,64,91,93,97,101,105,111,117]);r=28
 dg=lambda ss:hashlib.sha256(b''.join(len(x).to_bytes(8,'big')+x for x in ss)).hexdigest()
 assert dg(tr)=='89bc001f8a88056d1597a73c7ae6832dc5ba17d87800ca273464c1e2f3d37b74' and dg(te)=='975a4ac8563b19098a07fa0f895c274d29be1f83a2e9548f9c48d3f54882a3c7'
 @lru_cache(None)
 def base(h):return exact_back(B,h)
 @lru_cache(None)
 def rank(h,counts):
    v,d=base(h);k,f=cutstats(cache_cuts(v,d,dict(counts),r));return k,tuple(map(float,f))
 stats=defaultdict(list);ds=defaultdict(lambda:[0.]*4);gain=0;t0=time.perf_counter()
 for raw in te:
    tab=defaultdict(Counter);prev=None;s=b'';h=(256,256)
    for x in raw:
        _,c,_=hists(tab.get(prev,{}),s) if prev is not None else (0,{},{});v,d=base(h)
        k,f=rank(h,tuple(sorted(c.items()))) if c else (1,(0,0,0,0))
        if c:gain+=math.log1p(r/256*(c.get(x,0)*d/(sum(c.values())*v[x])-1))
        for group in (('all','cache_available') if c else ('all',)):
            stats[group].append(k);ds[group]=[a+b for a,b in zip(ds[group],f)]
        if x in D:
            if s:
                if prev is not None:tab[prev][s,x]+=1
                prev=s
            s=b''
        else:s+=bytes([x])
        h=(h[-1],x)
 out={}
 for g,a in stats.items():
    a.sort();N=len(a);out[g]=dict(n=N,certified_k_at_most={str(k):sum(x<=k for x in a) for k in (1,2,4,8)},median_lower=a[(N-1)//2],p90=a[math.ceil(.9*N)-1],p99=a[math.ceil(.99*N)-1],max=a[-1],mean_deficit_for_k={str(k):z/N for k,z in zip((1,2,4,8),ds[g])})
 return dict(train_sha=dg(tr),eval_sha=dg(te),including_all_grouped_counts=True,scope='every next raw byte of 57 rows, officially TRAIN, previous internal holdout',gain_nats=gain,summary=out,seconds=time.perf_counter()-t0,distinct_cache_contexts=rank.cache_info().currsize)
if __name__=='__main__':print(json.dumps(run()),flush=True)
