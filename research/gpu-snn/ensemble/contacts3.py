# SPDX-License-Identifier: Apache-2.0
"""Train contact amplitudes, compile-time routing and foldable MMA parameters."""
import itertools,math
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import cupy as cp
from engine3 import Engine,F,N,P,MODES,verify
from train3 import Model,Problem,adam,optimize,choose_memory
import choice

KINDS=("random_ring","learn_ring","gain","factor","combined")
M=12
A=128*M
R=M*256

def directed_cycle(order):
    order=np.asarray(order,dtype=np.int32)
    if sorted(order.tolist())!=list(range(M)):raise ValueError("tile order")
    src=np.empty(M,np.int32);src[order]=np.roll(order,-1)
    return cp.asarray(np.r_[src,src.argsort()],cp.int32)

def validate_ring(ring):
    ids=cp.asnumpy(ring)
    order=[0]
    if ids.shape!=(2*M,) or ids.dtype!=np.int32 or sorted(ids[:M])!=list(range(M)):
        raise ValueError("expected a permutation")
    for _ in range(M-1):order.append(ids[order[-1]])
    if len(set(order))!=M or not np.array_equal(ids[M:],ids[:M].argsort()):
        raise ValueError("one ring and its inverse required")

def extra_args(weights):
    if len(weights)==3:return {}
    return dict(ring=weights[3],gain=weights[4])

def current_weights(model):
    w,a,h=model.params
    if model.factor:
        matrix=w[:R].reshape(M,16,16)+model.u@model.vv
        w=cp.concatenate((matrix.reshape(-1),w[R:]))
    return w,a,h,model.ring,model.gain

class ContactModel(Model):
    def __init__(self,p,kind,implementation=2,start=None):
        if kind not in KINDS+("direct",):raise ValueError("unknown structure")
        if implementation not in (2,3,4):raise ValueError("need recurrent adjoints")
        super().__init__(p,implementation)
        self.kind=kind
        self.factor=kind in ("factor","combined")
        self.rewire=kind in ("learn_ring","combined")
        self.ring=self.gain=None
        if start is not None:
            self.params=[x.copy() for x in start.weights[:3]]
            self.ring,self.gain=[None if x is None else x.copy() for x in start.weights[3:]]
        if self.ring is None and kind=="random_ring":
            self.ring=directed_cycle(self.rng.permutation(M))
        if self.ring is None and self.rewire:self.ring=directed_cycle(np.arange(M))
        if self.gain is None and kind in ("gain","combined"):self.gain=cp.ones(A,F)
        self.extra={}
        if self.factor:
            # Sylvester basis. Initially W + UV == W exactly, yet both factors
            # and W itself remain trainable on subsequent optimizer steps.
            basis=np.ones((1,1),np.float32)
            while len(basis)<16:basis=np.block([[basis,basis],[basis,-basis]])
            self.u=cp.asarray(np.tile(basis/4.,(M,1,1)),F)
            self.vv=cp.zeros_like(self.u)
            self.extra.update(u=self.u,v=self.vv)
        if self.gain is not None:self.extra["gain"]=self.gain
        self.moments={k:(cp.zeros_like(v),cp.zeros_like(v)) for k,v in self.extra.items()}
        if self.rewire:
            self.swaps=list(itertools.combinations(range(M),2))
            perms=np.repeat(np.arange(M)[None],len(self.swaps),0)
            for i,(a,b) in enumerate(self.swaps):perms[i,[a,b]]=[b,a]
            self.perms=cp.asarray(perms,cp.int32)
    def copy_weights(self):
        return tuple(None if w is None else w.copy() for w in current_weights(self))
    def forward_args(self,weights):return extra_args(weights)
    def train_args(self,w,x,y,m):
        p=self.p
        w,a,h,ring,gain=current_weights(self)
        if self.rewire:
            if not self.schedule:self.schedule=list(self.rng.permutation(len(self.swaps)))
            perm=self.perms[int(self.schedule.pop())]
            # Conjugation by a transposition preserves the single-cycle constraint.
            other=perm[ring.reshape(2,M)[:,perm]].reshape(-1)
            def score(mapping):
                z,_=p.gpu.forward(w,x,p.end,0,ring=mapping,gain=gain)
                u=((z-p.centre).reshape(-1,N)@h[:-1]+h[-1]).reshape(len(x),p.h,p.k)
                return p.loss(y,u,m)[0]
            accept=score(other)<score(ring)
            self.ring=cp.where(accept,other,ring)
            self.wins+=accept.astype(cp.int32)
            self.fitness_extra+=2*len(x)
        return w,dict(ring=self.ring,gain=self.gain)
    def extra_update(self,ctx,dg,mass,c1,c2):
        grad={}
        if self.factor:
            main=dg[:R].reshape(M,16,16)
            grad["u"]=main@self.vv.transpose(0,2,1)
            grad["v"]=self.u.transpose(0,2,1)@main
        if self.gain is not None:grad["gain"]=ctx[1]["dgain"].sum(0)
        for key,value in self.extra.items():
            adam(grad[key],mass,c1,c2,F(1),value,*self.moments[key])

def verify_contacts(p):
    """Check a non-identity cycle with signed, non-unit amplitudes on real inputs."""
    import oracle3
    gpu=p.gpu
    n=min(2,p.fit);t=min(p.t,p.segment+1)
    if t<2:return {"no_recurrent_tick":True}
    xs=cp.ascontiguousarray(p.initial_projection(n)[:,:t])
    ring=directed_cycle(np.arange(M)[::-1])
    gain=cp.cos(cp.arange(A,dtype=F))
    y=cp.sin(cp.arange(n*t*N,dtype=F)).reshape(n,t,N)
    z,ctx=gpu.forward(gpu.base,xs,False,2,ring=ring,gain=gain)
    g,dx=gpu.backward(ctx,y);gain_g=ctx[1]["dgain"].sum(0)
    pre=ctx[1]["v"].get()
    partials=[oracle3.reference(gpu.base.get(),gpu.portal,pre[i],y[i].get(),
               ring=ring.get(),gain=gain.get()) for i in range(n)]
    report={}
    for key,v,ref in (("matrix",g[:R],np.sum([r[0] for r in partials],0)[:R]),
                      ("other",g[R:],np.sum([r[0] for r in partials],0)[R:]),
                      ("gain",gain_g,np.sum([r[2] for r in partials],0)),
                      ("drive",dx,np.stack([r[1] for r in partials]))):
        value=np.linalg.norm(v.get()-ref)/max(np.linalg.norm(ref),np.finfo(np.float32).tiny)
        report[key]=float(value)
        if not np.isfinite(value) or value>t*np.finfo(np.float16).eps:raise ArithmeticError(report)
    z2,b=gpu.forward(gpu.base,xs,False,3,ring=ring,gain=gain)
    g2,dx2=gpu.backward(b,y)
    if not all(bool(cp.array_equal(v,w)) for v,w in ((z,z2),(g,g2),(dx,dx2),(gain_g,b[1]["dgain"].sum(0)))):
        raise RuntimeError("replay changed routed dynamics")
    report["replay_equal"]=True
    return report

def describe(out,model,weights):
    ring,gain=weights[3:]
    if ring is not None:validate_ring(ring)
    out.update(method=model.kind,optimizer_parameters=P+sum(x.size for x in model.extra.values()),
               exported_core_parameters=P+(0 if gain is None else A),
               changed_addresses=0 if ring is None else int((ring[:M]!=(cp.arange(M)+1)%M).sum()),
               changed_amplitudes=0 if gain is None else int((gain.astype(cp.float16)!=1.).sum()))
    return out
