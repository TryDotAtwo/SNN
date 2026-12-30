# SPDX-License-Identifier: Apache-2.0
"""Adaptive inhibitory currents inside the same hybrid warp. Development splits only."""
import sys,math,json,time
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import cupy as cp
from engine3 import Engine,N,F,P,NW
from train3 import adam,timed
from contacts3 import ContactModel,Expert
from peers import EventProblem,BOUNDS
from peer_run import fit,native_test,save,emit,check_time
from native_events import EventMatrix
from ingress import PARENT
from exchange import TRANSFER
import oracle3
from resident3 import Kernel

class Current(ContactModel):
    def __init__(self,p,kind,mode):
        if kind not in ("direct","factor") or mode not in ("spike","both"):
            raise ValueError("full BPTT with direct or folded weights")
        super().__init__(p,kind,2)
        if not p.gpu.adaptive:raise ValueError("adaptive build")
        self.policy=mode
        scale=1.-p.gpu.profile["leak"]
        if not 0<scale<=1:raise ValueError("need a dissipative initial leak")
        self.scale=cp.asarray([1.,scale,scale],F)[:,None]
        self.coeff=cp.zeros((3,N),F)
        self.coeff[0]=cp.asarray(self.rng.uniform(BOUNDS[0,1],BOUNDS[1,1],N),F)
        self.low,self.high=cp.asarray(BOUNDS[:,1:,None])
        self.active=cp.asarray([1.,float(mode=="both"),1.],F)[:,None]
        self.first=cp.zeros_like(self.coeff);self.second=cp.zeros_like(self.coeff)
    def copy_weights(self):return super().copy_weights()+(self.coeff*self.scale,)
    def forward_args(self,weights):
        return dict(adapt=weights[5])
    def train_args(self,w,x,y,m):
        effective,kw=super().train_args(w,x,y,m)
        return effective,dict(kw,adapt=self.coeff*self.scale)
    def extra_update(self,ctx,dg,mass,c1,c2):
        super().extra_update(ctx,dg,mass,c1,c2)
        g=ctx[1]["dadapt"].sum(0)*self.scale
        adam(g,mass,c1,c2,self.active,self.coeff,self.first,self.second)
        cp.clip(self.coeff,self.low,self.high,out=self.coeff)

class Fitted(Expert):
    def __init__(self,p,w,name):
        super().__init__(p,w[:5],name)
        self.adapt=w[5]
    def forward_args(self,weights):return dict(adapt=self.adapt)
    def save(self,path):
        raise NotImplementedError("local comparison object, use copy_weights with kinetics")

def verify(p,unchanged):
    # Exercise the first segment boundary and the nonzero feedback terms.
    t=min(p.t,p.segment+1);b=min(p.fit,2)
    x=cp.ascontiguousarray(p.initial_projection(b)[:,:t])
    gpu=p.gpu
    m=Current(p,"direct","both")
    init=m.copy_weights()[5]
    base=unchanged.forward(unchanged.base,x,False,0)[0]
    got=gpu.forward(gpu.base,x,False,0,adapt=init)[0]
    if not bool(cp.array_equal(base,got)):raise ArithmeticError("zero-current start changed spikes")
    # Interior point of all active coefficient ranges.
    kin=(m.scale*(m.low+(m.high-m.low)*cp.arange(1,N+1,dtype=F)[None]/(N+1))).astype(F)
    s,ctx=gpu.forward(gpu.base,x,False,2,adapt=kin)
    err=cp.sin(cp.arange(b*t*N,dtype=F)).reshape(b,t,N)
    dg,dx=gpu.backward(ctx,err)
    dk=ctx[1]["dadapt"].sum(0)
    v=ctx[1]["v"].get();hist=ctx[1]["trace"].get()
    rho,a,q=kin.get().astype(np.float16).astype(np.float64)
    h=hist.astype(np.float64)
    step=(h*rho).astype(np.float16).astype(np.float64)
    step=(step+s.get()*q).astype(np.float16).astype(np.float64)
    step=(step+a*v).astype(np.float16)
    if np.any(hist[:,0]) or not np.array_equal(hist[:,1:],step[:,:-1]):
        raise ArithmeticError("half2 current recurrence")
    refs=[oracle3.reference(gpu.base.get(),gpu.portal,v[j],err[j].get(),
                        adapt=kin.get(),trace=hist[j]) for j in range(b)]
    result=dict(prefix=t,zero_start=True,trace_exact=True)
    diff={}
    for key,actual,ref in (("weights",dg,np.sum([r[0] for r in refs],axis=0)),
            ("drive",dx,np.stack([r[1] for r in refs])),("adaptive",dk,np.sum([r[2] for r in refs],axis=0))):
        e=np.linalg.norm(actual.get()-ref)/max(np.linalg.norm(ref),np.finfo('f').tiny)
        if not np.isfinite(e) or e>t*np.finfo(np.float16).eps:raise ArithmeticError((key,float(e)))
        diff[key]=float(e)
    result["relative_l2"]=diff
    return result

def service(p,m,w,src):
    # Retain the same transport boundary and measurement schedule as peer_service.
    stamp=timed()
    expert=Fitted(p,w,m.kind)
    kernel=Kernel(expert)
    pack=timed()-stamp
    n=len(src)-src.cut
    rec=[]
    for b in sorted({1,min(n,p.batch)}):
        a=src[p.fit:p.fit+b].get()
        engine=kernel.bind(b)
        engine.load(a);engine.capture()
        ref=m.predict(a,w)
        y=engine.predict(a)
        if not np.isfinite(y).all():raise FloatingPointError("invalid resident result")
        decisions=int((ref.argmax(-1)!=y.argmax(-1)).sum())
        if decisions:raise ArithmeticError("resident decisions changed")
        count=math.ceil(math.sqrt(n)) if b==1 else math.ceil(n/b)
        times=[]
        for _ in range(count):
            start=time.perf_counter()
            engine.predict(a)
            times.append(time.perf_counter()-start)
        left,right=cp.cuda.Event(),cp.cuda.Event()
        left.record()
        for _ in range(count):engine.launch()
        right.record();right.synchronize()
        rec.append(dict(batch=b,calls=count,layout=kernel.layout(4,b),changed=decisions,
                 max_abs=float(np.max(np.abs(ref-y))),decisions=b,host_median_s=float(np.median(times)),
                 host_mean_s=float(np.mean(times)),device_s=cp.cuda.get_elapsed_time(left,right)*.001/count))
    return dict(pack_s=pack,records=rec,build=kernel.profile)

def main(task,rev,folder,finish):
    root=Path(folder);start=timed()
    check_time(finish)
    prior=json.loads((root/("ingress_"+task+"-"+TRANSFER+".json")).read_text())
    source=json.loads((root/(task+"-"+PARENT+".json")).read_text())
    seed=prior["seed"];kind=prior["warp"]
    src=EventMatrix(task,"train",seed)
    base=Engine(seed,"warp_build")
    p=EventProblem(base,src,seed)
    if p.description()!=prior["plan"] or src.meta!=prior["source"]:raise ValueError("development mismatch")
    p.centre_readout()
    gpu=Engine(seed,"adaptive_build",adaptive=True)
    gpu.configure(p.batch,p.t,p.end)
    p.gpu=gpu
    out=dict(task="adapt_"+task,revision=rev,parent=TRANSFER,source=src.meta,
        plan=prior["plan"],device=gpu.profile,seed=seed,method=kind,
        initial_val_loss=prior["warp_val_loss"],unmodified_profile=base.profile["layout"],
        prior_train_s=next(r["train_s"] for r in source["rows"] if r["method"]==kind),
        status="training",rows=[])
    out["oracle"]=verify(p,base)
    emit("check",out["oracle"])
    def score(m,w,name):return native_test(m,w,name,src,p.fit,p.batch,seed)[0]
    dest=root/(out["task"]+"-"+rev+".json")
    if dest.is_file():
        old=json.loads(dest.read_text())
        if old["plan"]!=out["plan"] or old["revision"]!=rev:raise ValueError("recovery mismatch")
        out["rows"]=old["rows"]
    for mode in ("spike","both"):
        if any(r["mode"]==mode for r in out["rows"]):continue
        check_time(finish)
        m=Current(p,kind,mode)
        row,w=fit(p,kind,m,score,finish)
        row.update(mode=mode,active_parameters=(2 if mode=="spike" else 3)*N,
                   nonzero_feedback=[int((x.astype(cp.float16)!=0).sum()) for x in w[5][1:]],
                   end_service=service(p,m,w,src))
        row["train_parameters"]+=row["active_parameters"]
        row["inference_parameters"]+=row["active_parameters"]
        row["allocated_kinetic_bytes"]=w[5].nbytes
        out["rows"].append(row)
        save(dest,out)
        emit("adapt",task,mode,row["val_loss"],row["best_step"],row["train_s"],
             row["end_service"]["records"][0])
    out.update(status="complete",elapsed_s=timed()-start)
    save(dest,out)

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:4],float(sys.argv[4]))
