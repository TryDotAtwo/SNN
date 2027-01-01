# SPDX-License-Identifier: Apache-2.0
"""One resident GPU warp per trained lower network and input record."""
import ctypes as ct
import numpy as np
import cupy as cp
from resident3 import I,V,Job,build,cycle
from engine3 import F,N,ptr,check

def signature(e):
    return (tuple(cycle(e.weights[3])),e.weights[4] is not None,
            getattr(e,"rule",0),getattr(e,"slow",True) and getattr(e,"adapt",None) is not None,
            0 if getattr(e,"mix",None) is None else e.mix.shape[1]//32)

class Bank:
    """Homogeneous instruction schedule. Parameters can all differ.
    Output axes are warp, record, response time, output coordinate.
    Open input only. Never supply ground truth to simulate a closed roll-out.
    """
    def __init__(self,experts,batch,width=1,link=False,*,split=False,roll=False):
        self.experts=list(experts)
        e=self.experts[0];p=e.p
        n=self.n=len(self.experts)
        if not 1<=batch<=65535 or not 1<=width<=32 or n%width:raise ValueError("shape")
        if p.end and p.t>65535:raise ValueError("counter capacity")
        key=signature(e)
        if any(signature(m)!=key or (m.p.d,m.p.t,m.p.k,m.p.end,m.p.increment)!=(p.d,p.t,p.k,p.end,p.increment)
               for m in self.experts):raise ValueError("partition into compatible banks first")
        _,_,rule,slow,banks=key
        if not isinstance(link,bool):raise TypeError("link must be boolean")
        self.width=width;self.link=link;self.batch=batch;self.p=p
        self.roll=roll
        if roll and (not split or p.end):raise ValueError("roll requires resumable temporal experts")
        self.kind=4 if p.end else 5
        lib,self.profile=build(e.weights[3],e.weights[4],adaptive=slow,banks=banks,rule=rule,
                               only=self.kind,vector=slow,bank=True,roll=roll)
        self.lib=lib
        lib.plan7.argtypes=[I,I,I,V]
        lib.fire7.argtypes=[V,V,I,I,I,I,I,V,I,I,V,V]
        rec=(I*4)()
        for cached in (1,0):
            rc=lib.plan7(width,cached,int(split),ct.byref(rec))
            if not rc:break
            if rc!=9:check(rc)
        check(rc)
        self.cached=cached
        self.profile.update(zip("blocks_per_sm regs local shared".split(),rec))
        self.profile.update(width=width,cached=cached,warps_per_sm=width*rec[0])
        if self.profile["local"]:self.profile["inspect_spills"]=True
        self.pool=cp.empty((n,lib.size_res()),cp.uint8)
        self.saved=cp.empty((n,batch,2+int(slow)+int(p.end),N//2),cp.uint32) if split else None
        length=1 if roll else p.t
        self.raw=cp.empty((batch,length,p.d),F)
        self.drive=cp.empty((n,batch*length,32),F)
        self.inputs=cp.empty((n,batch*length,32*banks),F) if banks else self.drive
        self.out=cp.empty((n,batch,1 if roll else p.h,p.k),F)
        self.response=cp.empty((n,batch,N),F) if p.end else self.out
        self.mu,self.sd,self.a,self.h,self.centre,self.ys,self.y0=[
            cp.stack([cp.asarray(x,dtype=F) for x in seq]) for seq in zip(*[
                (m.p.mu,m.p.sd,m.weights[1],m.weights[2],m.p.centre,m.p.ys,m.p.y0)
                for m in self.experts])]
        self.mu=self.mu.reshape(n,1,-1);self.sd=self.sd.reshape(n,1,-1)
        self.centre=self.centre.reshape(n,1,-1)
        self.ys=self.ys.reshape(n,1,-1);self.y0=self.y0.reshape(n,1,-1)
        self.mix=cp.stack([m.mix for m in self.experts]) if banks else None
        if not p.end:
            self.reader=cp.stack([cp.vstack([m.weights[2][:-1]*m.p.ys,
                (m.weights[2][-1]-m.p.centre@m.weights[2][:-1])*m.p.ys+m.p.y0]).T
                for m in self.experts]).copy(order="C")
        if roll:
            enc=self.a[:,:-1]/self.sd[:,:,None].reshape(n,p.d,1)
            bias=self.a[:,None,-1]-self.mu@enc
            self.folded=cp.ascontiguousarray(cp.concatenate((enc,bias),axis=1))
        self.descriptors=[]
        size=lib.job_bytes7()
        if size!=Job.token_drive.offset:raise RuntimeError("Job ABI")
        for i,m in enumerate(self.experts):
            j=Job();self.descriptors.append(j)
            j.batch,j.ticks,j.channels,j.classes,j.portal=batch,p.t,p.d,p.k,m.p.gpu.portal
            j.w=ptr(m.weights[0]);j.gain=ptr(m.weights[4])
            if roll:j.initial=ptr(self.raw);j.encoder=ptr(self.folded[i])
            if slow:j.adapt=ptr(m.adapt)
            if banks:j.mix=ptr(self.mix[i])
            if not p.end:j.reader=ptr(self.reader[i])
            j.x=ptr(self.inputs[i]);j.answers=ptr(self.response[i])
            check(lib.prep_res(ct.byref(j),ptr(self.pool[i]),cp.cuda.get_current_stream().ptr))
        self.jobs=cp.asarray(np.frombuffer(b"".join(bytes(j)[:size] for j in self.descriptors),np.uint8))

    def encode(self):
        if self.roll:raise ValueError("use ClosedHierarchy")
        x=(self.raw.reshape(1,-1,self.p.d)-self.mu)/self.sd
        cp.matmul(x,self.a[:,:-1],out=self.drive)
        self.drive+=self.a[:,None,-1]
        cp.tanh(self.drive,out=self.drive)
        if self.mix is not None:cp.matmul(self.drive,self.mix,out=self.inputs)

    def run(self,begin=0,end=None,feedback=None):
        if end is None:end=self.p.t
        if self.roll and end!=begin+1:raise ValueError("one physical step required")
        if not 0<=begin<end<=self.p.t:raise ValueError("invalid segment")
        if self.saved is None and (begin or end!=self.p.t or feedback is not None):
            raise ValueError("enable split")
        if feedback is not None and (feedback.shape!=(self.batch,self.n) or feedback.dtype!=F):
            raise ValueError("feedback buffer")
        check(self.lib.fire7(ptr(self.jobs),ptr(self.pool),self.n,self.batch,self.width,
                             int(self.link),self.cached,ptr(self.saved),begin,end,ptr(feedback),cp.cuda.get_current_stream().ptr))

    def __call__(self,x):
        if x.shape!=self.raw.shape:raise ValueError("input layout")
        self.raw[:]=cp.asarray(x,dtype=F)
        self.encode();self.run()
        if self.p.end:
            y=(self.response-self.centre)@self.h[:,:-1]
            self.out[:,:,0]=(y+self.h[:,None,-1])*self.ys+self.y0
        elif self.p.increment:self.out+=self.raw
        return self.out

    def verify(self,x):
        """Compare after identical encoding, before terminal GEMM or residual."""
        if self.link:raise ValueError("check self-routing before enabling the ring")
        self.raw[:]=cp.asarray(x,dtype=F)
        self.encode();self.run()
        ref=cp.empty_like(self.response[0])
        z=None if self.p.end else cp.empty((self.batch,self.p.t,64),cp.uint32)
        stream=cp.cuda.get_current_stream().ptr
        for i,j in enumerate(self.descriptors):
            q=Job.from_buffer_copy(j);q.answers=ptr(ref);q.z=ptr(z)
            for k in ([4] if self.p.end else [5,7]):
                check(self.lib.launch_res(ct.byref(q),ptr(self.pool[i]),k,32,stream))
            if not cp.array_equal(ref,self.response[i]):raise ArithmeticError(("warp mismatch",i))
        return self.n
