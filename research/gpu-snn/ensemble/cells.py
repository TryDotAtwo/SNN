# SPDX-License-Identifier: Apache-2.0
"""One 1984-cell hybrid warp. Replicas share gradients, state is private."""
from dataclasses import dataclass
from itertools import product
import copy,math,json,time
from types import SimpleNamespace
import numpy as np
import cupy as cp
from engine3 import Engine,F,P,N,NW
from train3 import Problem,adam,optimize,timed,state_changes
from contacts3 import Expert,prepare_start
from currents import Current
import choice

# reset, coupling from voltage, coupling from spike
LAWS=dict(lif=(0,0,0),spike=(0,0,1),voltage=(0,1,0),pre=(0,1,1),
          post=(1,1,1),soft=(2,0,0),softpre=(2,1,1))
BANKS=(0,1,4,N//32)
SLOPES=("fast","box")
MATRICES=("direct","factor")

@dataclass(frozen=True)
class Plan:
    law:str
    banks:int
    slope:str
    matrix:str
    def __post_init__(self):
        if (self.law not in LAWS or self.banks not in BANKS or
            self.slope not in SLOPES or self.matrix not in MATRICES):
            raise ValueError("unsupported neuron, mixer or training method")
    @property
    def name(self):return f"{self.law}-{self.banks}-{self.slope}-{self.matrix}"
    @staticmethod
    def read(s):
        if isinstance(s,Plan):return s
        a,b,c,d=s.split("-")
        return Plan(a,int(b),c,d)
    @property
    def rule(self):return LAWS[self.law][0]
    @property
    def slow(self):return any(LAWS[self.law][1:])
    @property
    def path(self):
        # All remaining effects are folded into coefficients at export.
        return f"{self.rule}-{int(self.slow)}-{self.banks}"
    def parameters(self,p):
        kinetic=(int(self.slow)+sum(LAWS[self.law][1:]))*N
        mix=32*32*self.banks
        total=P+mix+kinetic+p.encoder.size+p.head.size
        return dict(inference_parameters=total,extra_current=kinetic,extra_input=mix,
                    training_parameters=total+(6144 if self.matrix=="factor" else 0),
                    physical_fp32=total-kinetic+int(self.slow)*3*N)

PLANS=tuple(Plan(*items) for items in product(LAWS,BANKS,SLOPES,MATRICES))
REFERENCE=Plan("lif",0,"fast","factor")
PRIOR=Plan("pre",0,"fast","factor")

def study_problem(p,gpu):
    q=copy.copy(p);q.gpu=gpu
    if not gpu.study:raise ValueError("study build required")
    gpu.configure(p.batch,p.t,p.end)
    return q

class CellModel(Current):
    def __init__(self,p,plan,start=None):
        self.plan=spec=Plan.read(plan)
        if not p.gpu.study:raise ValueError("study engine required")
        if start is not None and (spec.law,spec.banks)!=(start.plan.law,start.plan.banks):
            raise ValueError("continuation may change the optimizer but must preserve the cell and input graph")
        super().__init__(p,spec.matrix,"both",start)
        rule,a,b=LAWS[spec.law]
        self.active=cp.asarray([int(a or b),a,b],F)[:,None]
        self.mix=None
        if spec.banks:
            self.mix=cp.tile(cp.eye(32,dtype=F),(1,spec.banks)) if start is None else start.mix.copy()
            self.mm=cp.zeros_like(self.mix);self.mv=cp.zeros_like(self.mix)
    def copy_weights(self):
        return super().copy_weights()+(None if self.mix is None else self.mix.copy(),)
    def forward_args(self,w):
        return dict(adapt=w[5],mix=w[6],rule=self.plan.rule)
    def train_args(self,w,x,y,m):
        effective,kw=super().train_args(w,x,y,m)
        return effective,dict(kw,mix=self.mix,rule=self.plan.rule,box=self.plan.slope=="box")
    def input_gradient(self,x,dx):
        if self.mix is None:return dx
        g=dx.reshape(-1,self.mix.shape[1])
        self.dm=x.reshape(-1,32).T@g
        return (g@self.mix.T).reshape(x.shape)
    def extra_update(self,ctx,dg,mass,c1,c2):
        super().extra_update(ctx,dg,mass,c1,c2)
        if self.mix is not None:
            adam(self.dm,mass,c1,c2,F(1),self.mix,self.mm,self.mv)
            self.dm=None

class CellExpert(Expert):
    """Portable inference weights. No momenta, traces, examples or hidden states."""
    def __init__(self,p,w,plan):
        self.plan=plan=Plan.read(plan)
        super().__init__(p,w[:5],plan.name)
        self.adapt,self.mix=w[5:7]
        self.slow=plan.slow;self.rule=plan.rule
        if not p.gpu.study or any(v is not None for v in self.weights[3:]):
            raise ValueError("native study graph")
        if self.adapt.shape!=(3,N) or self.adapt.dtype!=F or not self.adapt.flags.c_contiguous:
            raise ValueError("cell coefficients")
        for i,enabled in enumerate(LAWS[plan.law][1:],1):
            if not enabled and bool(cp.any(self.adapt[i])):raise ValueError("inactive coupling")
        if plan.banks:
            if (self.mix is None or self.mix.shape!=(32,32*plan.banks)
                    or self.mix.dtype!=F or not self.mix.flags.c_contiguous):raise ValueError("mixer shape")
        elif self.mix is not None:raise ValueError("unexpected mixer")
    def forward_args(self,w):return dict(adapt=self.adapt,mix=self.mix,rule=self.rule)
    def finetune(self,x,y,*,seed,**kw):
        family=("end_class" if self.p.end else "step_class") if self.p.cls else "regression"
        return fit(x,y,family=family,seed=seed,increment=self.p.increment,start=self,**kw)
    def save(self,path):
        cf={k:getattr(self.p,k) for k in self.CONFIG}
        cf.update(name=self.plan.name,portal=self.p.gpu.portal,format=3)
        arrays={k:getattr(self.p,k).get() for k in self.ATTR}
        arrays.update({"w%d"%i:v.get() for i,v in enumerate(self.weights[:3])})
        if self.mix is not None:arrays["mix"]=self.mix.get()
        if self.slow:arrays["adapt"]=self.adapt.get()
        np.savez(path,config=json.dumps(cf),**arrays)
    @classmethod
    def restore(cls,cf,z,engine):
        if cf.pop("portal")!=engine.portal:raise ValueError("portal mismatch")
        if not engine.study:engine=Engine(engine.seed,"cell_build",study=True)
        plan=Plan.read(cf.pop("name"))
        p=SimpleNamespace(gpu=engine,**cf,**{k:cp.asarray(z[k]) for k in cls.ATTR})
        w=[cp.asarray(z["w%d"%i]) for i in range(3)]
        w.extend([None,None,cp.asarray(z["adapt"]) if plan.slow else cp.zeros((3,N),F),
                  cp.asarray(z["mix"]) if plan.banks else None])
        return cls(p,w,plan)

def fit(x,y,*,seed,family,fit_count=None,mask=None,passes=None,plans=None,
        start=None,metric=None,increment=False,engine=None,wall_s=None,
        deadline_s=None,remaining=1,history=(),ctc_blank=None,anchored=False,
        preserve_kernel=False,loss_price_s=None,service_batch=1):
    """Fit a classifier or a teacher-forced sequence, validating only on its suffix.

    Pass a constraint in seconds per call to require a measured
    latency per service_batch requests grouped in one call. Use real validation inputs. history contains costs
    of matched fits. Supply no test records. Set preserve_kernel=True
    to keep the originating law's inference graph. loss_price_s converts
    one validation-loss unit per remaining request to service seconds.
    With no measurements start with one prior deployment. Use plans=PLANS
    to request the entire experiment explicitly.
    """
    if not isinstance(service_batch,(int,np.integer)) or isinstance(service_batch,(bool,np.bool_)) or service_batch<1:
        raise ValueError("positive integer service batch")
    service_batch=int(service_batch)
    history=[h for h in history if h.get("service_batch",1)==service_batch]
    began=timed()
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    fit_count=choice.split(len(x)) if fit_count is None else fit_count
    if not 1<fit_count<len(x) or remaining<=0:raise ValueError("fit and development sets")
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class":mask[:,:-1]=False
    mask=np.asarray(mask,bool)
    if engine is None:engine=Engine(seed,"warp_build")
    if engine.study:raise ValueError("pass the baseline engine for unmodified centering")
    p=Problem(engine,x,y,mask,fit_count,seed,family,increment=increment)
    if start is None:p.centre_readout()
    else:prepare_start(p,start,x,y)
    gpu=start.p.gpu if start is not None else Engine(seed,"cell_build",study=True)
    q=study_problem(p,gpu)
    if passes is not None:
        if int(passes)!=passes or passes<1:raise ValueError("positive number of passes")
        q.passes=int(passes)
    objective=None
    if ctc_blank is not None:
        if family!="step_class":raise ValueError("CTC needs one prediction per frame")
        from ctc_loss import Transcripts,SequenceCell,edit_loss
        objective=Transcripts(y[:q.fit],mask[:q.fit],ctc_blank,anchored)
        if metric is None:metric=lambda a,b,v:edit_loss(a,b,v,ctc_blank)
    elif anchored:raise ValueError("anchor requires CTC")
    automatic=plans is None
    decision=None
    if loss_price_s is not None and (not math.isfinite(loss_price_s) or loss_price_s<0):
        raise ValueError("finite nonnegative seconds per loss unit")
    if plans is None:
        from cell_policy import recommend
        plans,decision=recommend(q,deadline_s=deadline_s,remaining=remaining,history=history,
                            start=start,preserve=preserve_kernel,price_s=loss_price_s,
                            wall_s=None if wall_s is None else max(0.,wall_s-(timed()-began)))
    plans=tuple(dict.fromkeys(Plan.read(z) for z in plans))
    origin=REFERENCE if start is None else start.plan
    if preserve_kernel and any(z.path!=origin.path for z in plans):
        raise ValueError("different deployed path requested")
    if not plans and start is None:raise ValueError("no training plans")
    free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
    # Per expanded channel: input, adjoint, mixed adjoint and optimizer slack.
    active=plans[:len(decision["actions"])] if automatic else plans
    width=max((z.banks for z in active),default=0)*32
    per=(q.t*(2*2*N+N//8+4*(q.d+32*3+2*width))+4*N*(q.segment+6)+4*P
         +4*q.h*(5*N+2*(N//32)*q.k+4*q.k))
    reserved=12*4*(P+q.encoder.size+q.head.size+3*N+32*width)
    limit=min(p.batch,q.gpu.wave,(free-reserved)//per)
    if limit<1:raise MemoryError("one full-gradient training record exceeds capacity")
    q.batches=math.ceil(q.fit/limit);q.batch=math.ceil(q.fit/q.batches)
    q.gpu.configure(q.batch,q.t,q.end)
    q.updates=q.passes*q.batches
    held=x[fit_count:];targets=y[fit_count:];used=mask[fit_count:]
    if q.end:targets=targets[:,-1:];used=used[:,-1:]
    if not used.any():raise ValueError("empty validation mask")
    def evaluate_outputs(z):
        if metric is not None:loss=metric(targets,z,used)
        elif q.cls:loss=np.mean(z[used].argmax(-1)!=targets[used].argmax(-1))
        else:loss=np.mean((z[used].astype(float)-targets[used])**2)
        if not np.isfinite(loss):raise ArithmeticError("validation")
        return {"loss":float(loss)}
    def score(model,w):
        return evaluate_outputs(np.concatenate([model.predict(held[i:i+q.batch],w)
            for i in range(0,len(held),q.batch)]))
    best=None;ledger=[]
    def consider(expert,row):
        nonlocal best
        # Checkpoint selection used the training graph. Compare final exports
        # on actual service requests. A path alone does not identify the answers.
        stamp=timed()
        service=expert.prepare(service_batch,remaining=remaining)
        def packets():
            for i in range(0,len(held),service_batch):
                a=held[i:i+service_batch];n=len(a)
                if n<service_batch:a=np.pad(a,((0,service_batch-n),(0,0),(0,0)))
                yield a,n
        service.predict(next(packets())[0])
        ready=time.perf_counter()
        elapsed=[];answers=[]
        for a,n in packets():
            t=time.perf_counter()
            v=service.predict(a)
            elapsed.append(time.perf_counter()-t)
            answers.append(np.asarray(v[:n]).copy())
        estimate=evaluate_outputs(np.concatenate(answers))["loss"]
        latency=float(np.median(elapsed))
        avg=float(np.mean(elapsed))
        row["service"]=dict(path=service.path,batch=service_batch,valid=len(held),
            val_loss=estimate,latency_s=latency,mean_s=avg,range_s=[min(elapsed),max(elapsed)],
            setup_s=ready-stamp,calibration_s=time.perf_counter()-stamp,calls=len(elapsed))
        if deadline_s is not None and latency>deadline_s:
            row["deferred"]="observed median exceeded constraint"
            return
        objective_cost=estimate if loss_price_s is None else remaining*(avg+loss_price_s*estimate)
        if best is None or objective_cost<best[0]:best=objective_cost,expert
    if start is not None:
        w=start.weights+(start.adapt,start.mix)
        keep=CellExpert(q,w,start.plan)
        loss=score(CellModel(q,start.plan,start),w)["loss"]
        ledger.append(dict(method="unchanged",val_loss=loss,best_step=0))
        consider(keep,ledger[-1])
    for i,spec in enumerate(plans):
        if automatic and i>=len(decision["actions"]) and best is not None:break
        budget=None if wall_s is None else wall_s-(timed()-began)
        if budget is not None and budget<=0:
            ledger.extend(dict(method=z.name,status="deferred",reason="wall budget") for z in plans[i:])
            break
        model=None
        try:
            model=(CellModel(q,spec,start) if objective is None else SequenceCell(q,spec,objective,start))
            rec,model,w,_=optimize(q,2,score,model=model,seconds=budget)
        except (ArithmeticError,cp.cuda.memory.OutOfMemoryError) as exc:
            if not automatic:raise
            ledger.append(dict(method=spec.name,status=type(exc).__name__))
            del model
            cp.get_default_memory_pool().free_all_blocks()
            continue
        rec.update(method=spec.name,**spec.parameters(q));ledger.append(rec)
        consider(CellExpert(q,w,spec),rec)
        del model,w
    if best is None:raise RuntimeError("no expert met the requested constraints")
    best[1].evidence=ledger
    best[1].decision=decision
    best[1].selection_s=timed()-began
    return best[1]
