# SPDX-License-Identifier: Apache-2.0
"""Fit paired lower populations on identical labelled records."""
from copy import copy
import math
import numpy as np
import cupy as cp
from cells import CellModel
from engine3 import P,N,NW,F,check
from peers import Peer
from joint7 import Joint,project
from ensemble7 import Ensemble
from upper7 import fit_addresses

def population(task,plan,count,*,views=False):
    """Seed only the graph coefficients. Reuse compiled code and training tensors."""
    if count<1:raise ValueError("population size")
    seeds=np.random.SeedSequence(task.seed).generate_state(count)
    for i,s in enumerate(seeds):
        p=copy(task);p.gpu=g=copy(task.gpu);p.seed=int(s)
        values=np.empty(P+2,np.float32)
        check(g.lib.seed3(p.seed,values.ctypes.data))
        if float(values[P])!=g.portal:raise ValueError("portal mismatch")
        g.base=cp.asarray(values[:P])
        if views:
            # A signed isometry of the existing drive preserves its singular
            # values and commutes with tanh. Spread time constants geometrically
            # between one tick and the full observable horizon.
            rng=np.random.default_rng(p.seed)
            perm=cp.asarray(rng.permutation(32))
            signs=cp.asarray(rng.choice([-1.,1.],32),F)
            p.encoder=cp.ascontiguousarray(p.encoder[:,perm]*signs)
            tau=math.exp(math.log(p.t)*(i/(count-1) if count>1 else .5))
            g.base[NW:NW+N]=F(min(math.exp(-1/tau),float(np.nextafter(np.float16(1),np.float16(0)))))
        yield CellModel(p,plan)

def readout_step(m,ix):
    p=m.p
    z=project(m,ix,p.t,False,features=True).reshape(-1,N)
    head=m.params[2]
    logits=(z@head[:-1]+head[-1]).reshape(len(ix),p.h,p.k)
    mask=p.mask[ix]
    _,dy=p.loss(p.y[ix],logits,mask)
    flat=dy.reshape(-1,p.k)
    dh=cp.vstack((z.T@flat,flat.sum(0)))
    from train3 import adam
    m.age+=1
    adam(dh,mask.sum(),F(1/(1-.9**m.age)),F(1/(1-.999**m.age)),F(1),
         head,m.m[2],m.v[2])

def initialize_upper(task,models,period,hidden):
    """Fit moments in a stream. The intercept is learned from zero."""
    p=copy(task);p.d=len(models)*p.k
    if p.end:p.t=math.ceil(task.t/period)
    total=cp.zeros(p.d,cp.float64);square=cp.zeros_like(total)
    for start in range(0,p.fit,p.batch):
        ix=cp.arange(start,min(start+p.batch,p.fit),dtype=cp.int32)
        unique={m:project(m,ix,period,False)[0] for m in dict.fromkeys(models)}
        x=cp.concatenate([unique[m] for m in models],axis=2).reshape(-1,p.d).astype(cp.float64)
        total+=x.sum(0);square+=(x*x).sum(0)
    n=p.fit*p.t
    mean=total/n
    p.mu=mean.astype(F)
    sd=cp.sqrt(cp.maximum(0,square/n-mean*mean)).astype(F)
    p.sd=cp.where(sd>0,sd,F(1))
    p.x=None
    return Peer(p,"RadLIF",hidden=hidden)

def fit(task,plan,count,period,hidden,pretrain,updates,*,mode,views=False,starts=None):
    """pretrain and updates are shared ordered batch-index iterables.
    Starts must already be aligned with the original task normalization.
    """
    if not 1<=period<=task.t or count<1:raise ValueError("population contract")
    if mode not in ("random","frozen","local","joint"):raise ValueError("training arm")
    if starts is not None:
        if views or mode=="random" or len(starts)!=count:raise ValueError("start contract")
        models=[]
        for start in starts:
            p=copy(task)
            for field in start.ATTR:
                if field=="centre":p.centre=start.p.centre
                elif not cp.array_equal(getattr(p,field),getattr(start.p,field)):
                    raise ValueError("checkpoint normalization")
            models.append(CellModel(p,plan,start))
    else:models=list(population(task,plan,count,views=views))
    for ix in pretrain:
        for m in models:
            if mode=="random":readout_step(m,ix)
            else:m.step(ix)
    upper=initialize_upper(task,models,period,hidden)
    run=Joint(models,upper,period)
    for ix in updates:run.batch(ix,"frozen" if mode=="random" else mode)
    experts=run.export()
    ctl=cp.zeros((hidden+1,count),F)
    return Ensemble(experts,upper,ctl,period,1,False,"off")

def intervention(fitted,training,batch):
    """Training supplies (raw fit samples, aligned fit indices) at fixed shape."""
    from bank7 import Bank
    if fitted.link:raise ValueError("fit the unlinked reference first")
    bank=Bank(fitted.experts,batch,split=True)
    ctrl=fit_addresses(bank,fitted.upper,fitted.period,training,fitted.upper.p.seed)
    return {name:Ensemble(fitted.experts,fitted.upper,ctrl,fitted.period,1,False,name)
            for name in ("off","address","rotate") if name!="rotate" or bank.n>1}
