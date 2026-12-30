# SPDX-License-Identifier: Apache-2.0
"""Learn one register-resident recurrent SNN from simultaneous independent records."""
import math,time
import numpy as np
import cupy as cp
from engine3 import Engine,F,N,NW,P,MODES,window,sync,size_buffers
import choice

def standardize(x):
    m=x.mean(0,dtype=cp.float64).astype(F)
    d=x.std(0,dtype=cp.float64).astype(F)
    return m,cp.where(d>0,d,F(1))

def timed():
    sync()
    return time.perf_counter()

def inference_arrays(w,enc,head,gate):
    return w*gate,enc,head

class Problem:
    """The caller orders independent groups and states the observation contract."""
    def __init__(self,engine,x,y,mask,fit,seed,family,*,increment=False):
        self.gpu=engine
        self.seed=seed
        self.count,self.t,self.d=x.shape
        self.k=y.shape[-1]
        self.fit=fit
        if not 1<fit<=len(x) or y.shape[:2]!=x.shape[:2] or mask.shape!=x.shape[:2]:
            raise ValueError("nonempty fit on aligned records")
        if family not in ("end_class","step_class","regression"):raise ValueError("family")
        self.end=family=="end_class"
        self.cls=family!="regression"
        if self.end and (not mask[:,-1].all() or mask[:,:-1].any()):raise ValueError("terminal mask")
        if not mask[:fit].any(1).all():raise ValueError("unlabelled training record")
        self.increment=increment
        a=cp.asarray(x[:fit],F)
        self.mu,self.sd=standardize(a.reshape(-1,self.d))
        self.x=(a-self.mu)/self.sd
        train=cp.asarray(y[:fit],F)
        keep=cp.asarray(mask[:fit],cp.bool_)
        if increment:
            if self.cls or self.d!=self.k:raise ValueError("additive state output")
            train=train-a
        if self.cls:
            self.y0=cp.zeros(self.k,F);self.ys=cp.ones(self.k,F)
        else:
            self.y0,self.ys=standardize(train[keep])
        if self.end:train,keep=train[:,-1:],keep[:,-1:]
        self.y=(train-self.y0)/self.ys
        self.mask=keep.astype(F)
        self.den=cp.asarray(self.mask.sum(1),F)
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
        self.limit=self.capacity()
        self.batches=(fit+self.limit-1)//self.limit
        self.batch=(fit+self.batches-1)//self.batches
        engine.configure(self.batch,self.t,self.end)
        self.passes=math.ceil(12*16/self.batches)
        self.updates=self.passes*self.batches
        self.decision_ticks=1 if self.end else self.t
        self.first_fit=None

    def capacity(self):
        # At most one resident wave. Equal microbatch across methods, allowing
        # for the largest full history, local classifiers and reverse segment.
        free=int(cp.cuda.runtime.memGetInfo()[0])+cp.get_default_memory_pool().free_bytes()
        persistent=4*(P+self.encoder.size+self.head.size)
        scratch=(N*2*self.t+(N//8+3*32*4+self.d*4)*self.t+4*N*(self.segment+2)+4*P
                 +4*self.h*(5*N+2*(N//32)*self.k+4*self.k))
        # parameters, two Adam states, best copy, mutation candidate, gradient,
        # masked parameters and update intermediates on both sides of the step.
        available=free-12*persistent
        if available<scratch:raise MemoryError("one record does not fit the training panel")
        return min(self.fit,self.gpu.wave,available//scratch)

    def initial_projection(self,n):
        a=self.x[:n]
        return cp.tanh(a@self.encoder[:-1]+self.encoder[-1])

    def centre_readout(self):
        # Fit-only centre shared by all methods, absorbable into the final bias.
        total=cp.zeros(N,cp.float64)
        for start in range(0,self.fit,self.batch):
            a=self.x[start:start+self.batch]
            x=cp.tanh(a@self.encoder[:-1]+self.encoder[-1])
            z,_=self.gpu.forward(self.gpu.base,x,self.end,0)
            total+=(z*self.mask[start:start+len(a),:,None]).sum((0,1),dtype=cp.float64)
            del z,_
        self.centre=(total/self.mask.sum()).astype(F)

    def panels(self):
        rng=np.random.default_rng(self.seed)
        for _ in range(self.passes):
            # All replicas share one update after a single reduction.
            for batch in np.array_split(rng.permutation(self.fit),self.batches):
                yield cp.asarray(batch,dtype=cp.int32)

    def loss(self,y,logits,m):
        if self.cls:
            z=logits-logits.max(-1,keepdims=True)
            p=cp.exp(z)
            den=p.sum(-1,keepdims=True)
            e=(p/den-y)*m[:,:,None]
            value=((cp.log(den[:,:,0])-(z*y).sum(-1))*m).sum()
        else:
            e=(logits-y)*m[:,:,None]
            value=(e*e).sum()/(2*self.k)
            e=e/self.k
        return value,e

    def signal(self,z,dy,head,mode,y,m):
        if mode==6:
            # Fixed local classifiers. A cell sees only the error of its
            # 32-cell group; no feedback through recurrent spikes.
            u=z.reshape(-1,N//32,32).transpose(1,0,2)
            r=u@self.projectors-y.reshape(1,-1,self.k)
            v=(r@self.projectors.transpose(0,2,1))/self.k
            credit=v.transpose(1,0,2).reshape(z.shape)*m[:,:,None]
        else:
            credit=(dy.reshape(-1,self.k)@head[:-1].T).reshape(z.shape)
        if self.end:credit=credit/math.sqrt(self.t)
        return cp.ascontiguousarray(credit,dtype=F)

    def description(self):
        return dict(records=self.count,fit=self.fit,ticks=self.t,d=self.d,k=self.k,
                    decision_ticks=self.decision_ticks,increment=bool(self.increment),
                    segment=self.segment,replica_capacity=self.gpu.wave,batch=self.batch,
                    batches_per_pass=self.batches,updates=self.updates,passes=self.passes,
                    core_parameters=P,readout_parameters=self.head.size,
                    encoder_parameters=self.encoder.size,live_replica_limit=self.limit)

# Adam defaults as published by Kingma & Ba. One set of moments per shared
# model, never one optimizer per example. Projection keeps a dissipative leak.
adam=cp.ElementwiseKernel(
    "float32 g, float32 mass, float32 coeff1, float32 coeff2, float32 active",
    "float32 p, float32 m, float32 v",
    """
    if(active!=0){
        float d=g/mass;
        m=fmaf(.9f,m,.1f*d);
        v=fmaf(.999f,v,.001f*d*d);
        p-=.001f*(m*coeff1)/(sqrtf(v*coeff2)+1.e-8f);
    }
    ""","one_adam3")

class Model:
    def __init__(self,problem,mode,engine_mode=None):
        self.p=problem
        self.mode=mode
        self.native=mode if engine_mode is None else engine_mode
        self.params=[problem.gpu.base.copy(),problem.encoder.copy(),problem.head.copy()]
        self.gate=cp.ones(P,F)
        self.m=[cp.zeros_like(x) for x in self.params]
        self.v=[cp.zeros_like(x) for x in self.params]
        self.age=0
        self.peak=0
        self.live=0
        self.wins=cp.zeros((),cp.int32)
        self.rng=np.random.default_rng(problem.seed)
        self.schedule=[]
        self.fitness_extra=0

    def copy_weights(self):
        w,e,h=self.params
        return w*self.gate,e.copy(),h.copy()

    def forward_args(self,weights):
        return {}
    def predict(self,x,weights=None,world=None):
        p=self.p
        weights=self.copy_weights() if weights is None else weights
        w,a,h=weights[:3]
        extra=self.forward_args(weights)
        x=cp.asarray(x,F,order="C")
        if x.ndim!=3 or x.shape[1:]!=(p.t,p.d):raise ValueError("input layout")
        if world:
            kind,law=world
            enc=a[:-1]/p.sd[:,None]
            enc=cp.vstack([enc,a[-1]-p.mu@enc])
            reader=cp.ascontiguousarray(cp.vstack([h[:-1]*p.ys,(h[-1]-p.centre@h[:-1])*p.ys+p.y0]).T)
            first=cp.ascontiguousarray(x[:,0])
            z=cp.tanh(first@enc[:-1]+enc[-1])
            # Only the first state is projected. run<true> generates the next.
            z=cp.broadcast_to(z[:,None],(len(x),p.t,32))
            y,_=p.gpu.forward(w,z,False,0,world=(kind,first,enc,reader,law),**extra)
        else:
            z=cp.tanh(((x-p.mu)/p.sd)@a[:-1]+a[-1])
            y,_=p.gpu.forward(w,z,p.end,0,**extra)
            y=((y-p.centre).reshape(-1,N)@h[:-1]+h[-1]).reshape(len(x),p.h,p.k)
            y=y*p.ys+p.y0
            if p.increment:y+=x
        return y.get()

    def propose(self,x,y,m):
        # Inherited dormant weights and moments are not destroyed. Flip one
        # cyclic diagonal in one tied 16x16 tile per generation. A shuffled
        # cycle gives each structural locus exactly one proposal before reuse.
        p=self.p
        w,_,h=self.params
        if not self.schedule:self.schedule=list(self.rng.permutation(12*16))
        gene=int(self.schedule.pop())
        row=cp.arange(16)
        ix=(gene//16)*256+16*row+(row+gene%16)%16
        other=self.gate.copy()
        other[ix]=1-other[ix]
        def value(gate):
            z,_=p.gpu.forward(w*gate,x,p.end,0)
            u=((z-p.centre).reshape(-1,N)@h[:-1]+h[-1]).reshape(len(x),p.h,p.k)
            return p.loss(y,u,m)[0]
        success=value(other)<value(self.gate)
        self.gate=cp.where(success,other,self.gate)
        self.wins+=success.astype(cp.int32)
        self.fitness_extra+=2*len(x)

    def train_args(self,w,x,y,m):
        if self.mode==7:self.propose(x,y,m)
        return w*self.gate,{}
    def extra_update(self,ctx,dg,mass,c1,c2):
        pass
    def step(self,ix,*,update=True):
        p=self.p
        w,a,h=self.params
        xb=p.x[ix];y=p.y[ix];m=p.mask[ix]
        x=cp.tanh(xb@a[:-1]+a[-1])
        effective,extra=self.train_args(w,x,y,m)
        z,ctx=p.gpu.forward(effective,x,p.end,self.native,**extra)
        z-=p.centre
        flat=z.reshape(-1,N)
        logits=(flat@h[:-1]+h[-1]).reshape(len(ix),p.h,p.k)
        value,dy=p.loss(y,logits,m)
        mass=m.sum()
        dy2=dy.reshape(-1,p.k)
        dh=cp.vstack((flat.T@dy2,dy2.sum(0)))
        dg=da=None
        if self.mode:
            signal=p.signal(z,dy,h,self.mode,y,m)
            dg,dx=p.gpu.backward(ctx,signal)
            current=(dx*(1-x*x)).reshape(-1,32)
            da=cp.vstack([xb.reshape(-1,p.d).T@current,current.sum(0)])
            if self.mode==1:dg=None
        self.peak=max(self.peak,size_buffers(ctx))
        self.live=max(self.live,cp.get_default_memory_pool().used_bytes())
        if update:
            self.age+=1
            c1=F(1/(1-.9**self.age));c2=F(1/(1-.999**self.age))
            self.extra_update(ctx,dg,mass,c1,c2)
            for i,d in enumerate((dg,da,dh)):
                if d is None:continue
                adam(d,mass,c1,c2,self.gate if i==0 else F(1),self.params[i],self.m[i],self.v[i])
            if dg is not None:
                cp.clip(w[NW:NW+N],0.,float(np.nextafter(np.float16(1),np.float16(0))),out=w[NW:NW+N])
                cp.maximum(w[NW+N:],F(np.finfo(np.float16).eps),out=w[NW+N:])
        return value/mass

def state_changes(p,weights):
    w,e,h=weights[:3]
    delta=(w.astype(cp.float16)!=p.gpu.base.astype(cp.float16))
    out={}
    for name,lo,hi in [("mma",0,3072),("tensor_bias",3072,4608),
                       ("tensor_to_cuda",4608,5504),("cuda_bias",5504,5952),
                       ("cuda_to_tensor",5952,6400),("leak",6400,8384),("threshold",8384,P)]:
        out[name]=int(delta[lo:hi].sum())
    out.update(encoder=int((e!=p.encoder).sum()),reader=int((h!=p.head).sum()))
    return out

def choose_memory(rows,remaining):
    # BPTT and replay produce the same update. Only paired measured times on
    # this device / dataset can steer execution of a later full-gradient arm.
    evidence=[]
    r={x["method"]:x for x in rows}
    if {"bptt","checkpoint"}<=set(r):
        a,b=r["bptt"],r["checkpoint"]
        for x,y in zip(a["curve"],b["curve"]):
            if x["step"]==y["step"] and x["from"]==y["from"]:
                n=x["step"]-x["from"]
                evidence.append(dict(cost={"bptt":x["interval_train_s"]/n,
                                           "checkpoint":y["interval_train_s"]/n}))
    if not evidence:return dict(action="bptt",reason="no paired history")
    return choice.schedule(evidence,["bptt","checkpoint"],remaining,probes=["additional_timing"])

def optimize(p,mode,validate,*,rows=(),seconds=None,notify=None,model=None):
    start=timed()
    decision=choose_memory(rows,p.updates) if mode==7 else None
    execution=MODES.index(decision["action"]) if decision else mode
    if model is None:model=Model(p,mode,execution)
    execution=model.native
    setup=timed()-start
    train_s=0.;nobs=0;curve=[]
    best=None
    t0=timed()
    from_step=0
    check=p.batches
    stop="work_complete"
    for step,ids in enumerate(p.panels(),1):
        value=model.step(ids)
        nobs+=len(ids)
        # Probe by geometrically increasing complete training passes.
        if step<check and step<p.updates:continue
        stamp=timed()
        interval=stamp-t0
        train_s+=interval
        loss=float(value)
        if not math.isfinite(loss):
            stop="nonfinite_training"
            break
        weights=model.copy_weights()
        scores=validate(model,weights)
        val=float(scores["loss"])
        if not math.isfinite(val):raise ArithmeticError("invalid validation score")
        row=dict(step=step,records=nobs,interval_train_s=interval,train_s=train_s,
                 elapsed_s=timed()-start,last_batch_loss=loss,val_loss=val)
        row["from"]=from_step
        curve.append(row)
        if best is None or val<best[0]["val_loss"]:best=(row,weights,scores)
        if notify:notify(MODES[mode],row)
        if step==p.updates:break
        check=min(step*2,p.updates)
        if seconds is not None and (timed()-start+interval*(check-step)/(step-from_step))>seconds:
            stop="remaining_wall_budget"
            break
        from_step=step
        t0=timed()
    if not best:raise ArithmeticError("no finite training checkpoint for "+MODES[mode])
    elapsed=timed()-start
    win,weights,scores=best
    out=dict(method=MODES[mode],implementation=MODES[execution],status=stop,steps=step,
             fit_setup_s=setup,search_s=elapsed,train_s=train_s,train_records=nobs,
             extra_proposal_records=model.fitness_extra,train_records_s=nobs/train_s,
             train_ticks_s=nobs*p.t/train_s,train_updates_s=nobs*p.t*N/train_s,
             generation_accepts=int(model.wins),native_buffers_bytes=model.peak,
             pool_live_observed_bytes=model.live,curve=curve,best_step=win["step"],
             best_train_s=win["train_s"],best_observed_s=win["elapsed_s"],val_loss=win["val_loss"],
             val=scores.get("metrics"),changed=state_changes(p,weights),decision=decision)
    if mode==7:out["masked_recurrent_weights"]=int((weights[0][:3072]==0).sum())
    return out,model,weights,scores

class Prediction:
    def __init__(self,model,weights,log):
        self.model,self.weights,self.evidence=model,weights,log
        self.name=min(log,key=lambda a:a["val_loss"])["method"]
    def predict(self,x):
        return self.model.predict(x,self.weights)

def fit(x,y,*,family,seed,mask=None,fit_count=None,metric=None,increment=False,engine=None):
    """Search on ordered development arrays; keep the chosen validation checkpoint.
    Prediction evaluates a supplied input sequence. Use run3 for interacting worlds."""
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class":mask[:,:-1]=False
    mask=np.asarray(mask,bool)
    n=fit_count if fit_count is not None else choice.split(len(x))
    if n>=len(x):raise ValueError("validation split required")
    p=Problem(engine or Engine(seed),x,y,mask,n,seed,family,increment=increment)
    p.centre_readout()
    def val(model,weights):
        z=np.concatenate([model.predict(x[start:start+p.batch],weights)
                          for start in range(n,len(x),p.batch)])
        truth=y[n:];m=mask[n:]
        if p.end:truth=truth[:,-1:];m=m[:,-1:]
        if metric is not None:loss=metric(truth,z,m)
        elif p.cls:loss=np.mean(z[m].argmax(-1)!=truth[m].argmax(-1))
        else:loss=np.mean((z[m].astype(float)-truth[m])**2)
        return {"loss":float(loss)}
    log=[];best=None
    for mode in range(len(MODES)):
        out,model,weights,_=optimize(p,mode,val,rows=log)
        log.append(out)
        if best is None or out["val_loss"]<best[0]:best=out["val_loss"],model,weights
    return Prediction(best[1],best[2],log)
