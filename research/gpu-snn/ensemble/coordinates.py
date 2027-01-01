# SPDX-License-Identifier: Apache-2.0
"""Fit-only coordinates for the 32-channel encoder and the initial leak distribution."""
import math
import numpy as np
import cupy as cp
from engine3 import NW,N,F
from train3 import adam,timed

def input_axes(problem):
    """Second moment of observed standardized training channels only.
    A rotation changes Adam's coordinate system. Equalizing the responses
    preserves their total mean-square scale in represented directions.
    """
    p=problem;t=timed();d=p.d;count=p.fit*p.t
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    # Symmetric solve plus two dense bases, gradient map and observation slab.
    capacity=(free-8*d*d*6)//max(1,p.t*d*(4+8))
    if capacity<1:raise MemoryError("training covariance")
    step=min(p.batch,capacity)
    gram=cp.zeros((d,d),cp.float64)
    for i in range(0,p.fit,step):
        a=p.x[i:min(i+step,p.fit)].reshape(-1,d).astype(cp.float64)
        gram+=a.T@a
    gram/=count
    lam,v=cp.linalg.eigh(gram)
    tol=np.finfo(np.float64).eps*max(count,d)*float(lam[-1])
    keep=lam>tol
    rank=int(keep.sum())
    if not rank:return {"native":None},{"rank":0,"elapsed_s":timed()-t}
    w=lam[keep]
    q=(v[:,keep]*cp.sqrt(w.mean()/w)[None,:]).astype(F)
    if not bool(cp.isfinite(q).all()):raise ArithmeticError("input axes")
    report=dict(rank=rank,channels=d,steps=count,smallest=float(w.min()),largest=float(w.max()),
                trace=float(w.sum()),epsilon=tol,elapsed_s=timed()-t)
    return {"native":None,"rotation":cp.ascontiguousarray(v,dtype=F),
            "equalized":cp.ascontiguousarray(q)},report

class Coordinates:
    def __init__(self,model,basis):
        self.basis=basis
        self.origin=model.params[1][:-1].copy()
        if basis.shape[0]!=self.origin.shape[0]:raise ValueError("input dimension")
        width=self.origin.shape[1]
        self.param=cp.zeros((basis.shape[1]+1,width),F)
        self.param[-1]=model.params[1][-1]
        self.m=cp.zeros_like(self.param);self.v=cp.zeros_like(self.param)
    def update(self,a,da,mass,c1,c2):
        z=cp.vstack((self.basis.T@da[:-1],da[-1]))
        adam(z,mass,c1,c2,F(1),self.param,self.m,self.v)
        a[:-1]=self.origin+self.basis@self.param[:-1]
        a[-1]=self.param[-1]

def configure(model,basis=None,kinetics="original"):
    if basis is not None:model.coordinates=Coordinates(model,basis)
    if kinetics=="original":return
    if kinetics not in ("mean","distributed"):raise ValueError("leak initialization")
    # Midpoints of equal log intervals from one tick to one observation.
    # A permutation avoids correlating the time scales with cell layout.
    p=model.p
    duration=np.exp(math.log(p.t)*(np.arange(N)+.5)/N)
    high=float(np.nextafter(np.float16(1.),np.float16(0.)))
    scale=np.minimum(np.exp(-1./duration),high).astype(np.float16).astype(np.float32)
    if kinetics=="mean":scale.fill(scale.mean(dtype=np.float64))
    else:scale=np.random.default_rng(p.seed).permutation(scale)
    model.params[0][NW:NW+N]=cp.asarray(scale)
