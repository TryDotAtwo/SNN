# SPDX-License-Identifier: Apache-2.0
"""Train contact amplitudes, compile-time routing and foldable MMA parameters."""
import itertools,math,copy,subprocess,time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import cupy as cp
from engine3 import Engine,F,N,P,MODES,verify
from train3 import Model,Problem,adam,optimize,choose_memory
import choice

KINDS=("random_ring","learn_ring","gain","factor","combined")
STATIC=("synapses","fold_synapses")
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
        if kind not in KINDS+STATIC+("direct",):raise ValueError("unknown structure")
        if implementation not in (2,3,4):raise ValueError("need recurrent adjoints")
        super().__init__(p,implementation)
        self.kind=kind
        self.factor=kind in ("factor","combined","fold_synapses")
        if kind in STATIC:
            # The mask is used by the optimizer. ContactModel's forward pass
            # always reads the true leak and threshold, never the mask.
            self.gate[6400:]=0.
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
    out.update(method=model.kind,optimizer_parameters=(6400 if model.kind in STATIC else P)+sum(x.size for x in model.extra.values()),
               exported_core_parameters=P+(0 if gain is None else A),
               changed_addresses=0 if ring is None else int((ring[:M]!=(cp.arange(M)+1)%M).sum()),
               changed_amplitudes=0 if gain is None else int((gain.astype(cp.float16)!=1.).sum()))
    return out

class Expert:
    """A portable single-warp checkpoint. No examples, optimizer, or training states."""
    ATTR="mu sd y0 ys centre".split()
    CONFIG="d k t h cls end increment".split()
    def __init__(self,p,weights,name):
        self.name=name
        self.p=SimpleNamespace(gpu=p.gpu,**{k:getattr(p,k) for k in self.ATTR+self.CONFIG})
        self.weights=tuple(weights)+(None,)*(5-len(weights))
        self._check()
    def _check(self):
        p=self.p;w,a,h,ring,gain=self.weights
        if w.shape!=(P,) or a.shape!=(p.d+1,32) or h.shape!=(N+1,p.k):raise ValueError("expert layout")
        if ring is not None:validate_ring(ring)
        if gain is not None and gain.shape!=(A,):raise ValueError("gain layout")
        if any(v is not None and (v.dtype!=F or not v.flags.c_contiguous) for v in (w,a,h,gain)):
            raise ValueError("contiguous FP32 parameters required")
        if p.t<1 or p.h!=(1 if p.end else p.t):raise ValueError("decision layout")
        if [getattr(p,k).shape for k in self.ATTR]!=[(p.d,),(p.d,),(p.k,),(p.k,),(N,)]:
            raise ValueError("normalization layout")
    def forward_args(self,weights):return extra_args(weights)
    def predict(self,x,world=None):
        return Model.predict(self,x,self.weights,world)
    def save(self,path):
        # Project experiments keep these checkpoints only on the originating host.
        import json
        cf={k:getattr(self.p,k) for k in self.CONFIG}
        cf.update(name=self.name,portal=self.p.gpu.portal,format=1)
        state={k:cp.asnumpy(getattr(self.p,k)) for k in self.ATTR}
        state.update({"w%d"%i:cp.asnumpy(v) for i,v in enumerate(self.weights) if v is not None})
        if hasattr(self,"adapt"):
            cf["format"]=2
            state["adapt"]=self.adapt.get()
        np.savez(path,config=json.dumps(cf),**state)
    @classmethod
    def load(cls,path,engine):
        import json
        with np.load(path,allow_pickle=False) as z:
            cf=json.loads(str(z["config"]))
            form=cf.pop("format")
            if form==3:
                from cells import CellExpert
                return CellExpert.restore(cf,z,engine)
            if form not in (1,2) or cf.pop("portal")!=engine.portal:raise ValueError("incompatible portal")
            if form==2 and not engine.adaptive:engine=Engine(engine.seed,"adaptive_build",adaptive=True)
            if form==1 and engine.adaptive:engine=Engine(engine.seed)
            name=cf.pop("name")
            p=SimpleNamespace(gpu=engine,**cf,**{k:cp.asarray(z[k]) for k in cls.ATTR})
            ws=[cp.asarray(z["w%d"%i]) if "w%d"%i in z else None for i in range(5)]
            if form==2:
                from currents import Fitted
                return Fitted(p,ws+[cp.asarray(z["adapt"])],name)
        return Expert(p,ws,name)
    def prepare(self,batch=1,world=None,*,strict=False,remaining=1,readout_history=()):
        """Bind a repeated service. Sequence readout can reorder FP32 sums.
        strict=True retains the reference implementation and its reduction order.
        """
        from resident3 import bind_service
        import subprocess
        if strict:return PortableService(self,world,"strict")
        try:
            b=bind_service(self,batch,world,remaining=remaining,history=readout_history)
            b.raw.fill(0)
            b.path="resident"
            return b.capture()
        except (OSError,RuntimeError,NotImplementedError,ValueError,AttributeError,
                subprocess.CalledProcessError,cp.cuda.memory.OutOfMemoryError) as exc:
            return PortableService(self,world,type(exc).__name__)
    def finetune(self,x,y,*,seed,**kwargs):
        family=("end_class" if self.p.end else "step_class") if self.p.cls else "regression"
        return fit_contacts(x,y,family=family,seed=seed,increment=self.p.increment,start=self,**kwargs)

class PortableService:
    def __init__(self,expert,world,reason):
        self.expert=expert;self.world=world;self.path="generic";self.reason=reason
    def predict(self,x):return self.expert.predict(x,self.world)

class ReadoutModel(Model):
    """Keep an existing graph and gain vector intact during cheap adaptation."""
    def __init__(self,p,mode,start):
        super().__init__(p,mode)
        self.extra=(None,None)
        if start is not None:
            self.params=[v.copy() for v in start.weights[:3]]
            self.extra=start.weights[3:]
    def train_args(self,w,x,y,m):return w,dict(ring=self.extra[0],gain=self.extra[1])
    def copy_weights(self):return super().copy_weights()+self.extra
    def forward_args(self,weights):return extra_args(weights)

def prepare_start(p,start,x,y):
    if start is None:return
    prev=start.p
    if (prev.end,prev.cls,prev.d,prev.k,prev.increment)!=(p.end,p.cls,p.d,p.k,p.increment):
        raise ValueError("input/output convention changed")
    if prev.gpu.portal!=p.gpu.portal:raise ValueError("change of recurrent portal")
    # Reuse the original coordinate system even when the new population shifts.
    for k in Expert.ATTR:setattr(p,k,getattr(prev,k))
    data=cp.asarray(x[:p.fit],F)
    p.x=(data-p.mu)/p.sd
    labels=cp.asarray(y[:p.fit],F)
    if p.increment:labels=labels-data
    if p.end:labels=labels[:,-1:]
    p.y=(labels-p.y0)/p.ys

def fit_contacts(x,y,*,family,seed,mask=None,fit_count=None,metric=None,increment=False,
                 start=None,structures=None,engine=None,passes=None,history=()):
    """Fit or fine-tune one expert. Validation stays outside the parameter updates.
    x, y are [records, ticks, channels]. New optimization starts with fresh Adam
    moments. An existing expert is always among the candidates at zero updates.
    An optional metric(y, scores, mask) returns a loss on the validation subset.
    """
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32)
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class":mask[:,:-1]=False
    mask=np.asarray(mask,bool)
    n=choice.split(len(x)) if fit_count is None else fit_count
    if n>=len(x):raise ValueError("reserve a validation set")
    resuming_current=hasattr(start,"adapt")
    if resuming_current and not getattr(engine,"adaptive",False):engine=start.p.gpu
    if not resuming_current and getattr(engine,"adaptive",False):engine=Engine(seed)
    engine=engine or (start.p.gpu if start is not None else Engine(seed))
    p=Problem(engine,x,y,mask,n,seed,family,increment=increment)
    if passes is not None:
        if int(passes)!=passes or passes<1:raise ValueError("positive number of passes")
        p.passes=int(passes);p.updates=p.passes*p.batches
    if start is None:p.centre_readout()
    else:prepare_start(p,start,x,y)
    def score(model,w):
        z=np.concatenate([model.predict(x[j:j+p.batch],w) for j in range(n,len(x),p.batch)])
        a=y[n:];m=mask[n:]
        if p.end:a=a[:,-1:];m=m[:,-1:]
        if not m.any():raise ValueError("empty validation")
        if metric is not None:loss=metric(a,z,m)
        elif p.cls:loss=np.mean(a[m].argmax(-1)!=z[m].argmax(-1))
        else:loss=np.mean((a[m].astype(float)-z[m])**2)
        if not np.isfinite(loss):raise ArithmeticError("invalid validation loss")
        return {"loss":float(loss)}
    best=None;log=[]
    if start is not None:
        if resuming_current:
            from currents import Fitted,Current
            a=Current(p,"direct","both",start)
            weights=start.weights+(start.adapt,)
            kept=Fitted(p,weights,start.name)
        else:
            a=ContactModel(p,"direct",start=start)
            weights=start.weights
            kept=Expert(p,weights,start.name)
        loss=score(a,weights)["loss"]
        log.append(dict(method="unchanged",best_step=0,val_loss=loss,search_s=0.))
        best=loss,kept
    # Random order is an experimental control; do not change an existing graph
    # merely to randomize it. For one tick no recurrent source can fire in time.
    native=start is None or all(v is None for v in start.weights[3:])
    automatic=structures is None
    if automatic and resuming_current:structures=("current","current_factor")
    if structures is None:
        structures=("frozen","input","direct")
        if p.t>1:
            structures+=("truncated",)
            if native:structures+=("eprop","local","evolution")
            structures+=("gain","factor","learn_ring","combined")+STATIC
            if p.end and native:structures+=("current","current_factor")
    structures=tuple(structures)
    current_names=("current","current_factor","current_spike")
    if resuming_current and any(k not in current_names for k in structures):
        raise ValueError("adaptive fine-tuning requires a current-preserving structure")
    adapted=p if engine.adaptive else None
    unavailable=None
    count=sum(k in KINDS+STATIC+("direct","evolution") for k in structures)
    full=choose_memory(history,p.updates*count) if count else None
    for kind in structures:
        q=p
        build_s=0.
        if kind in current_names:
            from currents import Fitted,Current
            if not p.end or not native:raise ValueError("adaptive current requires a native terminal expert")
            if unavailable:
                log.append(dict(method=kind,status="deferred",reason=unavailable))
                continue
            if adapted is None:
                tic=time.perf_counter()
                try:
                    candidate=copy.copy(p)
                    candidate.gpu=Engine(seed,"adaptive_build",adaptive=True)
                    candidate.limit=candidate.capacity()
                    candidate.batches=math.ceil(candidate.fit/candidate.limit)
                    candidate.batch=math.ceil(candidate.fit/candidate.batches)
                    candidate.gpu.configure(candidate.batch,p.t,p.end)
                    candidate.updates=p.passes*candidate.batches
                    adapted=candidate
                except (OSError,RuntimeError,MemoryError,subprocess.CalledProcessError) as exc:
                    if not automatic:raise
                    unavailable=type(exc).__name__
                    log.append(dict(method=kind,status="deferred",reason=unavailable,
                                    setup_s=time.perf_counter()-tic))
                    continue
                build_s=time.perf_counter()-tic
            q=adapted;mode=2
            model=Current(q,"factor" if kind=="current_factor" else "direct",
                          "spike" if kind=="current_spike" else "both",start)
        elif kind in ("frozen","input"):
            mode=MODES.index(kind)
            model=ReadoutModel(p,mode,start)
        elif kind in ("eprop","local","evolution"):
            if not native:raise ValueError("local traces and mutation require the native cycle without gains")
            mode=MODES.index(kind)
            implementation=MODES.index(full["action"]) if kind=="evolution" else mode
            model=Model(p,mode,implementation)
            if start is not None:model.params=[v.copy() for v in start.weights[:3]]
        else:
            mode=MODES.index(full["action"]) if kind not in MODES else MODES.index(kind)
            model=ContactModel(p,"direct" if kind in MODES else kind,mode,start=start)
        report,model,w,val=optimize(q,mode,score,model=model,rows=history)
        if isinstance(model,ContactModel):
            describe(report,model,w[:5])
            report["method"]=kind
        report["execution_plan"]=full if mode in (2,3,7) and kind not in ("bptt","checkpoint") else None
        if kind in current_names:
            active=(2 if kind=="current_spike" else 3)*N
            report.update(kinetic_parameters=active,adaptive_setup_s=build_s,
                          execution_plan=dict(action="bptt",reason="full gradient for the adaptive state"))
            report["optimizer_parameters"]+=active
            report["exported_core_parameters"]+=active
        log.append(report)
        if best is None or val["loss"]<best[0]:
            checkpoint=Fitted(q,w,kind) if kind in current_names else Expert(p,w,kind)
            best=val["loss"],checkpoint
    if best is None:raise ValueError("no candidates")
    best[1].evidence=log
    return best[1]
