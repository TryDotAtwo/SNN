# SPDX-License-Identifier: Apache-2.0
"""Budget-matched one-layer spiking peers. No test inputs at construction."""
import math
from functools import lru_cache
from pathlib import Path
import cupy as cp
import numpy as np
from engine3 import F,N,P,window
from train3 import adam,Problem
from native_events import Scaled

NAMES=("LIF","RLIF","adLIF","RadLIF")
WARP=("direct","gain","factor")
BOUNDS=np.array([[math.exp(-1/5), math.exp(-1/30),0.,0.],
                 [math.exp(-1/25),math.exp(-1/120),1.,2.]],np.float32)
I=np.int32

def width(p,rec,adapt,maxthreads):
    # One bias per cell, a common linear readout with intercept, no autapses.
    # Count independent inference coefficients, including the input map.
    cap=P+p.encoder.size+p.head.size
    b=p.d+1+(4 if adapt else 1)+p.k-int(rec)
    h=(math.isqrt(b*b+4*(cap-p.k))-b)//2 if rec else (cap-p.k)//b
    if h<1:raise ValueError("no cell fits")
    return min(N,h,maxthreads if rec else N)

def symbol(op,rec,adapt):
    return f"{op}<{str(rec).lower()},{str(adapt).lower()}>"

@lru_cache(None)
def module():
    symbols=[symbol(op,r,a) for op in ("unroll","adjoint","interact")
             for r in (False,True) for a in (False,True)]
    return cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(),
                        options=("-std=c++17",),name_expressions=symbols)

class Peer:
    def __init__(self,p,kind,*,hidden=None):
        if kind not in NAMES:raise ValueError(kind)
        self.rec=r=kind.startswith("R")
        self.adapt=a="ad" in kind
        self.kind=kind;self.p=p
        self.fwd,self.rev,self.closed=[module().get_function(symbol(op,r,a))
                                     for op in ("unroll","adjoint","interact")]
        device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.lanes=device["warpSize"]
        self.maximum=min(f.attributes["max_threads_per_block"] for f in (self.fwd,self.rev,self.closed))
        if hidden is not None and (not r or not 1<=hidden<=self.maximum//self.lanes*self.lanes):
            raise ValueError("recurrent CTA width")
        self.h=h=width(p,r,a,self.maximum) if hidden is None else hidden
        if 4*(4*h+p.k)+16>device["sharedMemPerBlock"]:raise ValueError("closed-loop head exceeds shared memory")
        self.lo,self.hi=cp.asarray(BOUNDS[:,:,None])
        rng=np.random.default_rng(p.seed)
        params=rng.uniform(*BOUNDS[:,:,None],size=(4,h))
        if not a:params[1:]=0.
        # With white, standardized drive and no reset, the variance of the
        # leaky state is (1-alpha)/(1+alpha) times the drive variance.
        scale=np.sqrt((1+params[0])/(1-params[0])/p.d)
        inp=np.vstack((rng.standard_normal((p.d,h))*scale,np.zeros(h)))
        head=np.vstack((rng.standard_normal((h,p.k))/math.sqrt(h),np.zeros(p.k)))
        if r:
            recurrent=np.linalg.qr(rng.standard_normal((h,h)))[0]
            np.fill_diagonal(recurrent,0.)
        else:recurrent=np.zeros((1,))
        self.params=[cp.asarray(x,F,order="C") for x in (inp,params,recurrent,head)]
        self.m=[cp.zeros_like(x) for x in self.params]
        self.v=[cp.zeros_like(x) for x in self.params]
        self.age=0;self.peak=0;self.live=0
        self.centre=cp.zeros(h,F)
        self.count=(p.d+1+(4 if a else 1))*h+(h+1)*p.k+int(r)*h*(h-1)
    def copy_weights(self):
        return tuple(v.copy() for v in self.params)
    def cta(self,b):
        h=self.h
        if self.rec:return (b,),((h+self.lanes-1)//self.lanes*self.lanes,),h*4
        # Two or more scheduling waves when possible. Avoid padding the
        # last CTA unnecessarily if B*H is small.
        w=self.lanes
        n=max(1,math.ceil(b*h/(self.p.gpu.sms*w)))
        threads=min(self.maximum,n*w)
        return ((b*h+threads-1)//threads,),(threads,),0
    def forward(self,x,weights,record):
        b,t,d=x.shape;h=self.h
        inp,par,r,_=weights
        drive=x.reshape(-1,d)@inp[:-1]
        drive+=inp[-1]
        zs=cp.empty((b,t,h),F)
        us=cp.empty_like(zs) if record else cp.empty(1,F)
        ws=cp.empty_like(zs) if record and self.adapt else cp.empty(1,F)
        grid,block,smem=self.cta(b)
        self.fwd(grid,block,(drive,par,r,us,ws,zs,I(b),I(t),I(h),I(record)),shared_mem=smem)
        return us,ws,zs
    def features(self,z):
        return z.sum(1,keepdims=True)/F(math.sqrt(z.shape[1])) if self.p.end else z
    def centre_readout(self):
        p=self.p;total=cp.zeros(self.h,cp.float64)
        for i in range(0,p.fit,p.batch):
            x=p.x[i:min(i+p.batch,p.fit)]
            z=self.features(self.forward(x,self.params,False)[2])
            total+=(z*p.mask[i:i+len(x),:,None]).sum((0,1),dtype=cp.float64)
        self.centre=(total/p.mask.sum()).astype(F)
    def backward(self,ctx,signal,x,terminal):
        us,ws,zs=ctx
        b,t,h=zs.shape
        par,r=self.params[1:3]
        dx=cp.empty_like(zs);aux=cp.zeros((b,4,h),F)
        grid,block,smem=self.cta(b)
        self.rev(grid,block,(us,ws,zs,par,cp.ascontiguousarray(r.T),cp.ascontiguousarray(signal),
              dx,aux,I(b),I(t),I(h),I(terminal)),shared_mem=smem)
        dp=aux.sum(0)
        flat=dx.reshape(-1,h)
        di=cp.vstack((x.reshape(-1,self.p.d).T@flat,flat.sum(0)))
        if hasattr(self,"input_adjoint"):self.input_adjoint(flat)
        dr=None
        if self.rec:
            # Block the artificial edge between two consecutive records.
            dx[:,0]=0
            dr=zs.reshape(-1,h)[:-1].T@flat[1:]
            cp.fill_diagonal(dr,0.)
        self.peak=max(self.peak,sum(v.nbytes for v in (us,ws,zs,signal,dx,aux,x)))
        self.live=max(self.live,cp.get_default_memory_pool().used_bytes())
        return di,dp,dr
    def step(self,ix,*,inputs=None):
        p=self.p;h=self.h
        x=p.x[ix] if inputs is None else inputs
        m=p.mask[ix]
        head=self.params[-1]
        ctx=self.forward(x,self.params,True)
        z=(self.features(ctx[2])-self.centre).reshape(-1,h)
        logits=(z@head[:-1]+head[-1]).reshape(len(x),p.h,p.k)
        value,dy=p.loss(p.y[ix],logits,m)
        flat=dy.reshape(-1,p.k);mass=m.sum()
        dh=cp.vstack((z.T@flat,flat.sum(0)))
        signal=flat@head[:-1].T
        if p.end:signal/=F(math.sqrt(p.t))
        grads=(*self.backward(ctx,signal,x,p.end),dh)
        self.age+=1
        c1=F(1/(1-.9**self.age));c2=F(1/(1-.999**self.age))
        for i,g in enumerate(grads):
            if g is not None:adam(g,mass,c1,c2,F(1),self.params[i],self.m[i],self.v[i])
        par=self.params[1]
        j=4 if self.adapt else 1
        cp.clip(par[:j],self.lo[:j],self.hi[:j],out=par[:j])
        return value/mass
    def predict(self,x,weights,world=None):
        p=self.p;h=self.h
        inp,par,r,head=weights
        x=cp.asarray(x,F,order="C")
        if x.shape[1:]!=(p.t,p.d):raise ValueError("input shape")
        if world:
            kind,law=world
            b=len(x);w=self.lanes
            first=cp.ascontiguousarray(x[:,0])
            enc=inp[:-1]/p.sd[:,None]
            enc=cp.vstack((enc,inp[-1]-p.mu@enc))
            reader=cp.ascontiguousarray(cp.vstack((head[:-1]*p.ys,
                    (head[-1]-self.centre@head[:-1])*p.ys+p.y0)).T)
            answer=cp.empty((b,p.t,p.k),F)
            threads=min(self.maximum,w*((h+w-1)//w))
            if law is None:law=cp.empty(1,cp.float64)
            self.closed((b,),(threads,),(first,enc,par,r,reader,law,answer,
                       I(p.t),I(p.d),I(h),I(p.k),I(kind)),shared_mem=(4*h+p.k)*4)
            return answer.get()
        z=self.features(self.forward((x-p.mu)/p.sd,weights,False)[2])
        y=((z-self.centre).reshape(-1,h)@head[:-1]+head[-1]).reshape(len(x),p.h,p.k)
        y=y*p.ys+p.y0
        if p.increment:y+=x
        return y.get()

class EventProblem(Problem):
    def __init__(self,engine,source,seed):
        if source.cut is None:raise ValueError("development data required")
        self.gpu=engine;self.seed=seed
        self.count,self.t,self.d=source.shape;self.k=source.k
        self.fit=fit=source.cut;self.end=self.cls=True;self.increment=False
        self.decision_ticks=1;self.first_fit=None
        self.y0=cp.zeros(self.k,F);self.ys=cp.ones(self.k,F)
        self.mask=cp.ones((fit,1),F);self.den=self.mask[:,0]
        self.y=cp.eye(self.k,dtype=F)[cp.asarray(source.y[:fit])][:,None,:]
        rng=np.random.default_rng(seed)
        if self.d<=32:
            q=np.eye(self.d,dtype=np.float32)[:,np.arange(32)%self.d]
        else:q=rng.choice([-1.,1.],size=(self.d,32))/math.sqrt(self.d)
        self.encoder=cp.asarray(np.vstack((q,np.zeros((1,32)))),F)
        self.head=cp.asarray(np.vstack((rng.standard_normal((N,self.k))/math.sqrt(N),
                                       np.zeros((1,self.k)))),F)
        # Fixed random local regressors, one for each group of 32 cells.
        self.projectors=cp.asarray(rng.choice([-1.,1.],size=(N//32,32,self.k))/math.sqrt(32),F)
        self.segment=window(self.t)
        self.h=1 if self.end else self.t
        self.centre=cp.zeros(N,F)
        # SpArch's public batch_size, further bounded by this device.
        self.limit=min(128,self.capacity())
        self.batches=math.ceil(fit/self.limit)
        self.batch=math.ceil(fit/self.batches)
        engine.configure(self.batch,self.t,self.end)
        # At least one Adam second-moment time constant and one full
        # validation patience interval of the published SHD recipe.
        self.passes=max(10,math.ceil(1000/self.batches))
        self.updates=self.passes*self.batches
        sums=cp.zeros(self.d,cp.float64);sq=cp.zeros_like(sums)
        for i in range(0,fit,self.batch):
            a=source[i:min(i+self.batch,fit)]
            sums+=a.sum((0,1),dtype=cp.float64);sq+=(a*a).sum((0,1),dtype=cp.float64)
        mu=sums/(fit*self.t)
        sd=cp.sqrt(cp.maximum(sq/(fit*self.t)-mu*mu,0.))
        self.mu=mu.astype(F);self.sd=cp.where(sd>0,sd,1.).astype(F)
        self.x=Scaled(source,self.mu,self.sd)
