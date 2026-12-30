# SPDX-License-Identifier: Apache-2.0
"""A development-only diagnostic of the 32-channel input bottleneck."""
import copy,json,math,sys,time
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from peers import Peer,EventProblem
from train3 import adam,timed
from engine3 import Engine,F
from peer_run import reload_private,native_test,fit,save,emit,check_time
from native_events import EventMatrix

PARENT="fa456c48a4f8ed488e083aba92ed6ee430116d3d"

class Input:
    def __init__(self,owner,source):
        self.owner=owner;self.source=source
    def __getitem__(self,ix):
        m=self.owner
        x=self.source[ix]
        m.current=x
        m.z=m.compress(x,m.enc)
        return m.z

class Compressed(Peer):
    """Preserve exactly the selected peer width, cells and initial readout."""
    def __init__(self,p,kind,mode,encoder):
        super().__init__(p,kind)
        self.raw=p
        self.p=q=copy.copy(p)
        self.enc=encoder.copy();q.d=self.enc.shape[1]
        q.x=Input(self,p.x)
        self.nonlinear=mode!="linear"
        self.frozen=mode=="warp_frozen"
        self.count+=self.enc.size+(q.d-p.d)*self.h
        q.mu=cp.zeros(q.d,F);q.sd=cp.ones(q.d,F)
        self.params[0]=cp.vstack((self.params[0][:q.d]*F(math.sqrt(p.d/q.d)),cp.zeros(self.h,F)))
        self.m[0]=cp.zeros_like(self.params[0]);self.v[0]=cp.zeros_like(self.params[0])
        self.me=cp.zeros_like(self.enc);self.ve=cp.zeros_like(self.enc)
    def compress(self,x,enc):
        a=x@enc[:-1]+enc[-1]
        return cp.tanh(a) if self.nonlinear else a
    def input_adjoint(self,signal):
        if self.frozen:return
        err=signal@self.params[0][:-1].T
        if self.nonlinear:err*=1-self.z.reshape(-1,self.p.d)**2
        self.grad=cp.vstack((self.current.reshape(-1,self.raw.d).T@err,err.sum(0)))
    def step(self,ids):
        value=super().step(ids)
        if not self.frozen:
            adam(self.grad,F(len(ids)),F(1/(1-.9**self.age)),F(1/(1-.999**self.age)),
                 F(1),self.enc,self.me,self.ve)
        return value
    def copy_weights(self):
        return super().copy_weights()+(self.enc.copy(),)
    def predict(self,x,w,world=None):
        z=self.compress((cp.asarray(x,F)-self.raw.mu)/self.raw.sd,w[-1])
        return super().predict(z,w[:-1],world)

def truncate(p,m,w,score,rank):
    # Optimal least-squares OUTPUT subspace on clean fitting examples.
    # The bias is preserved; the channel inputs are already centered.
    begin=timed()
    gram=cp.zeros((m.h,m.h),cp.float64)
    a=w[0][:-1]
    for off in range(0,p.fit,p.batch):
        u=(p.x[off:off+p.batch].reshape(-1,p.d)@a).astype(cp.float64)
        gram+=u.T@u
    values,vectors=cp.linalg.eigh(gram)
    basis=vectors[:,-rank:].astype(F)
    factored=(a@basis)@basis.T
    approx=(cp.vstack((factored,w[0][-1])),*w[1:])
    err=score(m,approx,m.kind)["loss"]
    return dict(rank=rank,retained=float(values[-rank:].sum()/values.sum()),val_loss=err,
                seconds=timed()-begin)

def main(task,rev,root,finish):
    root=Path(root);start=timed();check_time(finish)
    key=task+"-"+PARENT
    # Only development records and training checkpoints are accessed.
    anchor=json.loads((root/(key+".json")).read_text())
    byname={r["method"]:r for r in anchor["rows"]}
    kind=min(("LIF","RLIF","adLIF","RadLIF"),key=lambda k:byname[k]["val_loss"])
    core=min(("direct","gain","factor"),key=lambda k:byname[k]["val_loss"])
    seed=anchor["seed"]
    src=EventMatrix(task,"train",seed)
    p=EventProblem(Engine(seed,"warp_build"),src,seed)
    if p.description()!=anchor["plan"] or src.meta!=anchor["source"]:raise ValueError("development mismatch")
    private=root/("private-"+key)
    m=Peer(p,kind)
    w=reload_private(private/kind,m,kind)
    warped=reload_private(private/core,None,core)
    def score(model,weights,name):
        return native_test(model,weights,name,src,p.fit,p.batch,seed)[0]
    full=byname[kind]
    output=dict(task="ingress_"+task,revision=rev,parent=PARENT,status="training",peer=kind,
         warp=core,warp_val_loss=byname[core]["val_loss"],peer_val_loss=full["val_loss"],
         peer_parameters=full["train_parameters"],neurons=m.h,fit=p.fit,validation_n=len(src)-p.fit,
         plan=p.description(),seed=seed,source=src.meta,device=p.gpu.profile["gpu"],rows=[],
         spectral=truncate(p,m,w,score,p.encoder.shape[1]))
    emit("rank",task,kind,output["spectral"])
    for mode,enc in [("linear",p.encoder),("tanh",p.encoder),("warp_frozen",warped[1])]:
        check_time(finish)
        model=Compressed(p,kind,mode,enc)
        model.centre_readout()
        rec,weights=fit(p,kind,model,score,finish)
        rec.update(mode=mode,train_parameters=model.count-(model.enc.size if model.frozen else 0),
                   encoder_changed=int((weights[-1]!=enc).sum()))
        output["rows"].append(rec)
        emit("compressed",task,mode,rec["val_loss"],rec["best_step"],rec["train_s"])
    output.update(status="complete",elapsed_s=timed()-start)
    save(root/(output["task"]+"-"+rev+".json"),output)

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:4],float(sys.argv[4]))
