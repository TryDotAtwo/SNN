# SPDX-License-Identifier: Apache-2.0
"""Transcript or segment-constrained CTC. All dynamic programming is on the GPU."""
import copy
from pathlib import Path
import numpy as np
import cupy as cp
from cells import CellModel

kernel=cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(),"ctc")

class Transcripts:
    """Construct transcript targets once from aligned training labels.
    Adjacent occurrences of the same class require a separating blank.
    Frame ownership is used only in anchored mode.
    """
    def __init__(self,y,mask,blank,anchored=False):
        batch,t,k=y.shape
        if not 0<=blank<k or mask.shape!=(batch,t) or batch==0:raise ValueError("training layout")
        valid=mask.sum(1)
        if np.any(valid<1) or not np.array_equal(mask,np.arange(t)[None,:]<valid[:,None]):
            raise ValueError("CTC requires a nonempty contiguous prefix")
        raw=np.argmax(y,axis=-1)
        lab=[];owner=np.zeros_like(mask,dtype=np.int32)
        for i,n in enumerate(valid):
            z=[blank];prior=blank
            for j,a in enumerate(raw[i,:n].tolist()):
                if a!=blank:
                    if a!=prior:z.extend((a,blank))
                    owner[i,j]=len(z)-2
                prior=a
            lab.append(z)
        stride=max(map(len,lab));targets=np.full((batch,stride),blank,np.int32)
        for i,v in enumerate(lab):targets[i,:len(v)]=v
        self.shape=cp.asarray(np.column_stack((valid,list(map(len,lab)))),np.int32)
        self.labels=cp.asarray(targets);self.owner=cp.asarray(owner)
        self.anchored=bool(anchored);self.stride=stride
        self.t=t;self.k=k
        kernel.compile()
        warp=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["warpSize"]
        self.threads=min(kernel.attributes["max_threads_per_block"],((max(k,stride)+warp-1)//warp)*warp)
    def __call__(self,x,indices):
        b,t,k=x.shape;w=self.stride
        if (t,k)!=(self.t,self.k) or x.dtype!=cp.float32 or indices.shape!=(b,) or indices.dtype!=cp.int32:
            raise ValueError("logits and target layout")
        z=x-x.max(2,keepdims=True)
        probs=cp.ascontiguousarray(z-cp.log(cp.exp(z).sum(2,keepdims=True)))
        history=cp.empty((b,t,w),cp.float32);buf=cp.empty((b,2,w),cp.float32)
        grad=cp.zeros((b,t,k),cp.float32);loss=cp.empty(b,cp.float32)
        kernel((b,),(self.threads,),(probs,self.labels,self.shape,self.owner,cp.ascontiguousarray(indices),
            np.int32(t),np.int32(k),np.int32(w),np.int32(self.anchored),history,buf,grad,loss))
        return loss.sum(),grad

class SequenceCell(CellModel):
    """Replace the training loss. Weights and the inference graph are unchanged."""
    def __init__(self,p,plan,objective,start=None):
        q=copy.copy(p)
        super().__init__(q,plan,start)
        self.objective=objective
        q.loss=lambda y,z,mask:self.objective(z,self.ids)
    def step(self,ix,*,update=True):
        self.ids=ix
        return super().step(ix,update=update)

def verify(obj,logits,index):
    # Independent FP64 forward sensitivities for a deterministic direction.
    # Probability-domain recursion, renormalizing after every emission.
    x=logits.astype(np.float64)
    dx=np.sin(np.arange(x.size).reshape(x.shape))
    p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    dp=p*(dx-(p*dx).sum(1,keepdims=True))
    t,s=map(int,obj.shape[index].get())
    ids=obj.labels[index,:s].get();owner=obj.owner[index,:t].get()
    a=np.zeros(s);da=np.zeros(s);a[0]=1.
    loss=grad=0.
    for j in range(t):
        b=a.copy();db=da.copy()
        b[1:]+=a[:-1];db[1:]+=da[:-1]
        b[2:]+=a[:-2]*(ids[2:]!=ids[:-2]);db[2:]+=da[:-2]*(ids[2:]!=ids[:-2])
        if obj.anchored:
            active=np.arange(s)%2==0;active[owner[j]]=True
            b*=active;db*=active
        a=b*p[j,ids];da=db*p[j,ids]+b*dp[j,ids]
        mass=a.sum();d=da.sum()/mass
        a/=mass;da=da/mass-a*d
        loss-=np.log(mass);grad-=d
    loss-=np.log(a[-2:].sum());grad-=da[-2:].sum()/a[-2:].sum()
    observed,g=obj(cp.asarray(logits[None],cp.float32),cp.asarray([index],cp.int32))
    g=g[0].get()
    err=abs(float(observed)-loss)/max(abs(loss),1.)
    offset=abs((g*dx).sum()-grad)/max(1.,abs(grad))
    # Accumulated FP32 log sums and reverse posterior at depth t.
    tol=np.finfo(np.float32).eps*t*(abs(loss)+1)
    if not np.isfinite([err,offset]).all() or max(err,offset)>tol or np.any(g[t:]):
        raise ArithmeticError((err,offset,tol))
    return dict(relative_loss=float(err),directional_error=float(offset),padded_zero=True)

def edit_loss(target,pred,mask,blank):
    from audio_tasks import _distance
    from itertools import groupby
    distance=size=0
    def decode(row):return [c for c,_ in groupby(row.argmax(-1)) if c!=blank]
    for a,b,v in zip(target,pred,mask):
        y=decode(a[v]);distance+=_distance(y,decode(b[v]));size+=len(y)
    return distance/max(size,1)
