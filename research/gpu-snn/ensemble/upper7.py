# SPDX-License-Identifier: Apache-2.0
"""BPTT upper network and causal, checkpointed communication schedule."""
from copy import copy
from functools import lru_cache
from pathlib import Path
import math
import cupy as cp
from engine3 import F
from peers import Peer, I, symbol
from train3 import standardize

@lru_cache(None)
def continuation():
    tag=symbol("unroll",True,True)
    return cp.RawModule(code=Path(__file__).with_name("peers.cu").read_text(),
        options=("-std=c++17","-DCONTINUE_UPPER=1"),name_expressions=[tag]).get_function(tag)

def train_upper(task,messages,hidden,updates):
    """Only fit records, in original order. updates yields training index arrays."""
    b,t,d=messages.shape
    if b!=task.fit or not t or (not task.end and t!=task.t):
        raise ValueError("training observations")
    p=copy(task)
    p.t,p.d=t,d
    p.mu,p.sd=standardize(messages.reshape(-1,d))
    p.x=(messages-p.mu)/p.sd
    model=Peer(p,"RadLIF",hidden=hidden)
    model.centre_readout()
    for ix in updates:model.step(ix)
    return model

def segments(bank,period):
    if not 1<=period<=bank.p.t:raise ValueError("exchange period")
    if period<bank.p.t and bank.saved is None:raise ValueError("state storage required")
    for start in range(0,bank.p.t,period):
        yield start,min(start+period,bank.p.t)

def observe(bank,start,stop,feedback):
    bank.run(start,stop,feedback)
    if bank.p.end:
        # Prefix counts always normalized by sqrt(full length), as at the last tick.
        z=(bank.response-bank.centre)@bank.h[:,:-1]
        y=(z+bank.h[:,None,-1])*bank.ys+bank.y0
    else:
        # For increment prediction send the estimated increment.
        y=bank.response[:,:,start:stop]
    return cp.ascontiguousarray(y.transpose(1,2,0,3)).reshape(bank.batch,y.shape[2],-1)

def collect(bank,x,period):
    if x.shape!=bank.raw.shape:raise ValueError("record shape")
    bank.raw[:]=x
    bank.encode()
    return cp.concatenate([observe(bank,a,b,None) for a,b in segments(bank,period)],axis=1)

class Hierarchy:
    """Open records. Return current is held across the NEXT interval only."""
    def __init__(self,bank,model,period,controller,mode):
        self.bank=bank;self.model=model
        self.schedule=list(segments(bank,period))
        self.mode=mode
        p=model.p
        if (model.kind!="RadLIF" or p.d!=bank.n*bank.p.k or p.k!=bank.p.k or
            p.end!=bank.p.end or p.t!=(len(self.schedule) if p.end else bank.p.t)):
            raise ValueError("upper/lower mismatch")
        if controller.shape!=(model.h+1,bank.n) or controller.dtype!=F:raise ValueError("controller")
        if mode not in ("address","rotate","off") or (mode=="rotate" and bank.n<2):
            raise ValueError("control")
        self.controller=controller
        self.route=(cp.arange(bank.n,dtype=cp.int32)-int(mode=="rotate"))%bank.n
        self.enabled=cp.asarray(float(mode!="off"),dtype=F)
        self.amplitude=cp.asarray(abs(bank.p.gpu.portal),dtype=F)
        self.resume=continuation()
        self.state=cp.empty((bank.batch,4,model.h),F)
        self.buffer=cp.empty((bank.batch,bank.n),F)
        self.result=cp.empty((bank.batch,p.h,p.k),F)
        self.graph=None

    def advance(self,x,start):
        m=self.model;p=m.p;bank=self.bank
        inp,par,r,head=m.params
        grid,block,smem=m.cta(bank.batch)
        drive=((x-p.mu)/p.sd).reshape(-1,p.d)@inp[:-1]
        drive+=inp[-1]
        z=cp.empty((bank.batch,x.shape[1],m.h),F)
        self.resume(grid,block,(drive,par,r,z,z,z,I(bank.batch),I(x.shape[1]),I(m.h),
            I(-1 if p.end else 0),self.state,I(start!=0)),shared_mem=smem)
        return z

    def address(self):
        signal=self.state[:,2]@self.controller[:-1]+self.controller[-1]
        self.buffer[:]=self.enabled*self.amplitude*cp.sign(signal[:,self.route])

    def readout(self,z):
        m=self.model;p=m.p;head=m.params[-1]
        return ((z-m.centre)@head[:-1]+head[-1])*p.ys+p.y0

    def pipeline(self):
        p=self.model.p;bank=self.bank
        bank.encode()
        for start,stop in self.schedule:
            x=observe(bank,start,stop,self.buffer if start else None)
            z=self.advance(x,start)
            if stop<bank.p.t:self.address()
            if p.end:
                if stop<bank.p.t:continue
                z=self.state[:,3:4]/F(math.sqrt(p.t))
            y=self.readout(z)
            if p.increment:y+=bank.raw[:,start:stop]
            if p.end:self.result[:]=y
            else:self.result[:,start:stop]=y

    def state_transfer(self):
        # Logical lower checkpoint bytes, not measured DRAM traffic.
        boundaries=(self.bank.p.t if self.bank.roll else len(self.schedule))-1
        return 2*boundaries*self.bank.saved.nbytes if boundaries else 0

    def predict(self,x):
        return self(x).get()

    def capture(self):
        # Keep the graph's temporary allocations in a private pool. No other
        # allocations may use it after capture. One instance per concurrent stream.
        self.pool=cp.cuda.MemoryPool()
        self.stream=cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()
        with self.stream,cp.cuda.using_allocator(self.pool.malloc):
            self.bank.raw.fill(0)
            self.pipeline()
            self.stream.synchronize()
            self.stream.begin_capture()
            self.pipeline()
            self.graph=self.stream.end_capture()
        return self

    def __call__(self,x):
        if self.graph is None:raise RuntimeError("capture before serving")
        if x.shape!=self.bank.raw.shape:raise ValueError("input shape")
        self.bank.raw[:]=cp.asarray(x,dtype=F)
        self.graph.launch(cp.cuda.get_current_stream())
        return self.result

def per_record(m,msg,ix):
    p=m.p
    z=m.forward((msg-p.mu)/p.sd,m.params,False)[2]
    h=m.params[-1]
    pred=(m.features(z)-m.centre)@h[:-1]+h[-1]
    y=p.y[ix]
    if p.cls:
        a=pred-pred.max(-1,keepdims=True)
        loss=cp.log(cp.exp(a).sum(-1))-(a*y).sum(-1)
    else:loss=((pred-y)**2).mean(-1)*F(.5)
    return (loss*p.mask[ix]).sum(1)/p.mask[ix].sum(1),z

def fit_addresses(bank,m,period,training,seed):
    """training yields (raw fit batch, aligned fit indices) only.
    Re-simulate a single signed intervention and its opposite at the
    same boundary, with zero signal everywhere else.
    """
    import numpy as np
    rng=np.random.default_rng(seed)
    cuts=list(segments(bank,period))
    if len(cuts)<2:raise ValueError("no causal effect with one interval")
    h=m.h
    cross=cp.zeros((h+1,bank.n),cp.float64)
    amplitude=F(abs(bank.p.gpu.portal))
    if amplitude==0:raise ValueError("no portal current unit")
    seen=0
    for raw,ix in training:
        if len(ix)!=bank.batch or raw.shape!=bank.raw.shape:raise ValueError("batch")
        if bool(cp.any((cp.asarray(ix)<0)|(cp.asarray(ix)>=m.p.fit))):raise ValueError("fit indices")
        bank.raw[:]=raw
        bank.encode()
        j=int(rng.integers(1,len(cuts)))
        signs=cp.asarray(rng.choice([-1.,1.],size=(bank.batch,bank.n)),F)
        def trial(delta):
            msg=cp.concatenate([observe(bank,a,b,delta if i==j else None)
                                for i,(a,b) in enumerate(cuts)],axis=1)
            return per_record(m,msg,ix)
        plus,z=trial(amplitude*signs)
        minus,_=trial(-amplitude*signs)
        previous=j-1 if m.p.end else cuts[j][0]-1
        features=cp.concatenate((z[:,previous],cp.ones((len(ix),1),F)),axis=1)
        target=(minus-plus)[:,None]*signs
        cross+=features.astype(cp.float64).T@target.astype(cp.float64)
        seen+=len(ix)
    if not seen:raise ValueError("no training observations")
    return (cross/seen).astype(F)

def verify_schedule(bank,model,x,period):
    """No-return segmentation must preserve every lower output and upper state."""
    msg=collect(bank,x,period)
    segmented=bank.response.copy()
    bank.run()
    if not cp.array_equal(bank.response,segmented):raise ArithmeticError("lower resume")
    ctl=cp.zeros((model.h+1,bank.n),F)
    live=Hierarchy(bank,model,period,ctl,"off").capture()
    live(x)
    p=model.p
    u,w,z=model.forward((msg-p.mu)/p.sd,model.params,True)
    expected=cp.stack((u[:,-1],w[:,-1],z[:,-1]),axis=1)
    return dict(max_state_delta=float(cp.abs(expected-live.state[:,:3]).max()),
                changed_final_spikes=int(cp.count_nonzero(z[:,-1]!=live.state[:,2])),
                lower_exact=True)

@lru_cache(None)
def transition():
    return cp.RawKernel(Path(__file__).with_name("world7.cu").read_text(),"transition")

class ClosedHierarchy(Hierarchy):
    """Only x[:, :1] crosses the inference boundary. No teacher forcing."""
    def __init__(self,bank,model,period,controller,mode,world):
        super().__init__(bank,model,period,controller,mode)
        kind,law=world
        p=bank.p
        if (not bank.roll or p.end or kind not in (1,2,3) or
            (p.d,p.k)!={1:(3,3),2:(2,1),3:(p.k,p.k)}[kind] or
            bool(p.increment)!=(kind==1) or model.p.increment!=p.increment):
            raise ValueError("world shape or response convention")
        if kind!=3 and (law is None or law.dtype!=cp.float64 or law.size!=(4 if kind==1 else 11)):
            raise ValueError("missing dynamics")
        self.world_spec=world
        self.world=kind
        self.law=cp.ascontiguousarray(law) if kind!=3 else cp.empty(1,cp.float64)
        self.next_state=transition()
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.threads=props["warpSize"]
        self.grid=(bank.batch+self.threads-1)//self.threads

    def pipeline(self):
        b=self.bank
        for start,stop in self.schedule:
            for t in range(start,stop):
                b.run(t,t+1,self.buffer if start else None)
                x=cp.ascontiguousarray(b.response.transpose(1,2,0,3)).reshape(b.batch,1,-1)
                y=self.readout(self.advance(x,t))
                if b.p.increment:y+=b.raw
                self.result[:,t:t+1]=y
                if t+1<b.p.t:
                    self.next_state((self.grid,),(self.threads,),
                        (b.raw,self.result,self.law,I(self.world),I(b.batch),I(b.p.t),I(b.p.k),I(t)))
            if stop<b.p.t:self.address()

    def __call__(self,x):
        return super().__call__(x[:,:1])
