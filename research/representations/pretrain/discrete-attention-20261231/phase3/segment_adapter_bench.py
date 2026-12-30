import base64,hashlib,math,json,sys,time,resource,pathlib
from collections import Counter,defaultdict
from segment_adapter import *
from test_segment_adapter import test
def bg(rows,d,order=2):
    out=[];hist=[256]*order
    for b in d:
        n,k,c=rows[()];v=(c[b]+.5)/(n+128)
        for i in range(1,order+1):
            if a:=rows.get(tuple(hist[-i:])):
                n,k,c=a;v=(c[b]+k*v)/(n+k)
        out.append(v);hist=(hist+[b])[-order:]
    return out
def makebg(docs):
    rows=defaultdict(Counter)
    for d in docs:
        hist=[256,256]
        for b in d:
            for k in (0,1,2):rows[tuple(hist[-k:]) if k else ()][b]+=1
            hist=(hist+[b])[-2:]
    c={k:(sum(v.values()),len(v),v) for k,v in rows.items()}
    return [bg(c,d) for d in docs]
def bench(docs,heads):
    t0=time.perf_counter()
    assert len(docs) in (335,1308)
    qs=makebg(docs);n=sum(map(len,docs))
    zero=math.fsum(math.fsum(map(math.log,q)) for q in qs)
    ans=dict(docs=len(docs),raw_bytes=n,bg_bpb=-zero/(n*math.log(2)),prep_sec=time.perf_counter()-t0,heads=[])
    for c in heads:
        s0=time.perf_counter()
        rs=[sources(c['op'],d) for d in docs]
        t1=time.perf_counter();dd=dict(raw_structure=c['op'],retrieve_sec=t1-s0,methods={})
        for mode in ['strict','kmp','segment']:
            t2=time.perf_counter()
            xs=[lcp_bounds(d,r) if mode=='segment' else bytes_proposed(d,r,a,mode) for d,(r,a) in zip(docs,rs)]
            t3=time.perf_counter()
            gains=[]
            for m in range(4):
                w=m/4
                ll=math.fsum(full_logprob(d,q,r,w,xi) if mode=='segment' else byte_score(d,q,xi,w)
                      for d,q,(r,a),xi in zip(docs,qs,rs,xs))
                gains.append(ll-zero)
            dd['methods'][mode]=dict(gain_nats=gains,best_grid=max(range(4),key=lambda k:gains[k]),
                             bpb=(-zero-max(gains))/(n*math.log(2)), trace_sec=t3-t2,grid_sec=time.perf_counter()-t3)
        ans['heads'].append(dd)
    ans['total_cpu_wall_sec']=time.perf_counter()-t0
    return ans
