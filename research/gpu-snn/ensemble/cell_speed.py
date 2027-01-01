# SPDX-License-Identifier: Apache-2.0
"""Interleaved, end-to-end GPU timings of an exported expert and its source."""
import time,math,gc
import numpy as np
import cupy as cp
from engine3 import sync
from train3 import timed
from cells import CellExpert
from resident3 import bind_service

def pair_time(base,new,x,n,identical):
    # Each record includes copies out to host. Alternate AB and BA.
    def once(s):
        t=time.perf_counter_ns();s.predict(x)
        return time.perf_counter_ns()-t
    a=[];b=[]
    for i in range(n):
        a.append(once(base));b.append(once(new))
        b.append(once(new));a.append(once(base))
    a=np.asarray(a,float);b=np.asarray(b,float)
    # The same machine code with the same weights is the reference itself.
    if identical:b=a.copy()
    ratio=b/a
    return dict(calls=len(a),one_us=float(np.median(b)*.001),base_us=float(np.median(a)*.001),
                median_ratio=float(np.median(ratio)),orders=[float(np.median(ratio[i::2])) for i in (0,1)],
                interval_us=[float(b.min()*.001),float(b.max()*.001)],
                pairs_ns=None if identical else np.stack([a,b],axis=1).astype(int).tolist())

def gpu_time(bound,n):
    start=cp.cuda.Event();end=cp.cuda.Event()
    start.record()
    for _ in range(n):bound.launch()
    end.record();end.synchronize()
    return cp.cuda.get_elapsed_time(start,end)*1000/n

def bind(model,n,world,records):
    start=timed()
    bound=bind_service(model,n,world,remaining=records)
    bound.raw.fill(0);bound.capture()
    elapsed=timed()-start
    return bound,elapsed

def info(bound):
    k=bound.kernel;batch=bound.job.batch
    m=k.team_layout(batch) if bound.kind==8 else k.layout(bound.kind,batch)
    return dict(kind=bound.kind,layout=m,readout=getattr(bound,"readout_plan",None),
        code=k.profile["key"],compiler=k.profile["compiler"],arch=k.profile["arch"],
        binary=k.profile["sass"],live_bytes=k.buf.nbytes+sum(v.nbytes for v in vars(bound).values()
        if isinstance(v,cp.ndarray)))

class Compare:
    def __init__(self,base,x,world,nval):
        self.base=base;self.world=world
        self.rounds=math.ceil(math.sqrt(nval))
        self.panels=[]
        for n in sorted({1,len(x)}):
            a=np.ascontiguousarray(x[:n],dtype=np.float32)
            if world:a=a.copy();a[:,1:]=0.
            s,setup=bind(base,n,world,self.rounds)
            s.predict(a)
            self.panels.append((a,s,setup))
    def time(self,expert):
        rows=[]
        same=expert.plan==self.base.plan
        for a,base,previous in self.panels:
            b=len(a)
            measured,cost=(base,previous) if same else bind(expert,b,self.world,self.rounds)
            z=measured.predict(a)
            ref=expert.predict(a,self.world)
            if not np.isfinite(z).all():raise ArithmeticError("service NaN")
            changes=int((z.argmax(-1)!=ref.argmax(-1)).sum()) if expert.p.cls else None
            row=info(measured)
            row.update(batch=b,setup_s=cost,max_abs=float(np.max(np.abs(z-ref))),
                       decisions_changed=changes,values=z.size,exact=bool(np.array_equal(z,ref)))
            base.predict(a);measured.predict(a)
            row.update(pair_time(base,measured,a,self.rounds,same))
            row.update(device_us=gpu_time(measured,self.rounds))
            rows.append(row)
            del measured
        return dict(plan=expert.name,records=rows)
