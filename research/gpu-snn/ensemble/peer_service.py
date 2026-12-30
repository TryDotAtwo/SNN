# SPDX-License-Identifier: Apache-2.0
"""Matched graph measurement for the hybrid and independent spiking models."""
import math,time
import cupy as cp
import numpy as np
from engine3 import F,sync
from train3 import timed
from contacts3 import Expert
from peers import NAMES,WARP,I
from resident3 import Matmul,Kernel,Bound

class PeerBound(Bound):
    def __init__(self,m,weights,b,world):
        p=self.p=m.p;h=m.h
        inp,par,r,head=weights
        self.world=world;self.model=m
        self.weights=weights
        self.raw=cp.empty((b,1 if world else p.t,p.d),F)
        self.out=cp.empty((b,p.h,p.k),F)
        self.graph=None
        if world:
            kind,law=world
            enc=inp[:-1]/p.sd[:,None]
            enc=cp.vstack((enc,inp[-1]-p.mu@enc))
            reader=cp.ascontiguousarray(cp.vstack((head[:-1]*p.ys,
                       (head[-1]-m.centre@head[:-1])*p.ys+p.y0)).T)
            width=min(m.maximum,m.lanes*((h+m.lanes-1)//m.lanes))
            if law is None:law=cp.empty(1,cp.float64)
            self.layout=((b,),(width,),(4*h+p.k)*4)
            self.args=(self.raw,enc,par,r,reader,law,self.out,I(p.t),I(p.d),I(h),I(p.k),I(kind))
        else:
            self.obs=cp.empty_like(self.raw);self.mm=Matmul()
            self.drive=cp.empty((b*p.t,h),F)
            self.z=cp.empty((b*p.h,h),F)
            self.layout=m.cta(b)
            dummy=cp.empty(1,F)
            self.args=(self.drive,par,r,dummy,dummy,self.z,I(b),I(p.t),I(h),I(-1 if p.end else 0))
    def pipeline(self):
        g,b,s=self.layout;m=self.model;p=self.p
        if self.world:
            m.closed(g,b,self.args,shared_mem=s)
            return
        inp,_,_,head=self.weights
        cp.subtract(self.raw,p.mu,out=self.obs);cp.divide(self.obs,p.sd,out=self.obs)
        self.mm(self.obs.reshape(-1,p.d),inp[:-1],self.drive)
        cp.add(self.drive,inp[-1],out=self.drive)
        m.fwd(g,b,self.args,shared_mem=s)
        cp.subtract(self.z,m.centre,out=self.z)
        self.mm(self.z,head[:-1],self.out.reshape(-1,p.k))
        cp.add(self.out,head[-1],out=self.out)
        cp.multiply(self.out,p.ys,out=self.out);cp.add(self.out,p.y0,out=self.out)
        if p.increment:cp.add(self.out,self.raw,out=self.out)

def measure(model,w,kind,x,world,nval):
    """One validation prefix for end-to-end host and resident device timings.
    Batch timing covers one validation workload, single requests its square root. No test labels.
    """
    result=[]
    p=model.p
    warp=kind in WARP
    start=timed()
    if warp:kernel=Kernel(Expert(p,w,kind))
    build=timed()-start
    for b in sorted({1,len(x)}):
        a=np.ascontiguousarray(x[:b],dtype=np.float32)
        if world:a=a.copy();a[:,1:]=0
        tic=timed()
        if warp:service=kernel.bind(b,world)
        else:service=PeerBound(model,w,b,world)
        service.load(a);service.capture()
        prep=timed()-tic
        y=service.predict(a)
        ref=model.predict(a,w,world)
        if not np.isfinite(y).all():raise FloatingPointError("nonfinite service")
        n=math.ceil(nval/b)
        if b==1:n=math.ceil(math.sqrt(nval))
        # Include host staging, network execution and reading the full answer.
        latencies=[]
        for _ in range(n):
            t=time.perf_counter()
            service.predict(a)
            latencies.append(time.perf_counter()-t)
        left,right=cp.cuda.Event(),cp.cuda.Event()
        left.record()
        for _ in range(n):service.launch()
        right.record();right.synchronize()
        resident_s=cp.cuda.get_elapsed_time(left,right)*1.e-3/n
        rec=dict(batch=b,calls=n,graph_setup_s=prep,device_s=resident_s,
                 host_mean_s=float(np.mean(latencies)),host_median_s=float(np.median(latencies)),
                 host_min_s=min(latencies),host_max_s=max(latencies),elements=y.size,
                 max_abs=float(np.max(np.abs(y-ref))),rms=float(np.sqrt(((y-ref)**2).mean())))
        if p.cls:
            rec.update(decisions=y.shape[0]*y.shape[1],changed=int((y.argmax(-1)!=ref.argmax(-1)).sum()))
        if warp:rec["threads"]=service.width
        else:rec["threads"]=service.layout[1][0]
        result.append(rec)
        del service
    return dict(kind="closed" if world else "observed",kernel_setup_s=build,records=result)
