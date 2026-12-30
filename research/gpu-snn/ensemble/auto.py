# SPDX-License-Identifier: Apache-2.0
"""Fit the crossed hybrid family on user arrays, then reuse one selected plan."""
import ctypes as C
from time import perf_counter
import math
import numpy as np
import cupy as cp
from device import Device, check, wait
from matrix import Study, Trained
import choice,learn


def empirical(rows,records,probes=(),observe=None):
    """Equivalent schedules only. Callers supply independent, compatible
    sessions for this fitted model, hardware, input shape and service class.
    The calibration itself has already happened and is never billed again.
    """
    if not rows: return dict(action="batch",reason="no compatible burst evidence")
    options=sorted(set.intersection(*(set(row["cost"]) for row in rows)))
    if not options: return dict(action="batch",reason="no comparable treatment")
    return choice.schedule(rows,options,records,probes,observe)


class Plan(Trained):
    """No archive or test set is needed for prediction."""
    def predict(self,data,*,history=(),probes=(),observe=None):
        data=np.asarray(data,dtype=np.float32)
        if data.ndim!=3 or data.shape[0]<1 or data.shape[1:]!=self.shape:
            raise ValueError("expected nonempty [records,trained_ticks,trained_features]")
        self.last=empirical(history,len(data),probes,observe)
        option=self.last["action"]
        if option=="batch" or self.model["kind"]!=3 or not self.recipe["width"] or self.recipe.get("loop"):
            self.last["used"]="batch"
            return super().predict(data)
        if option not in ("ordinary","green","serial_event"):
            raise ValueError("unknown service")
        x=learn.encode(data,self.affine)
        z=self.device.job(x,**self.recipe)
        if z.p["mode"]:
            self.last["used"]="paged"
            return super().predict(data)
        self.device.predict(z,self.model)
        j=z.j
        z.bind("ready",cp.empty(j.n,cp.uint32))
        z.bind("timing",cp.empty((j.n,3),cp.uint64))
        audit=z.bind("audit",cp.empty(5,cp.uint32))
        wait()
        lib=self.device.lib
        # Time-limited concurrency followed by exact suffix completion.
        # A cold partition failure falls through to the ordinary producer.
        for action in ([option,"ordinary"] if option=="green" else [option]):
            service=C.c_void_p()
            props=(C.c_int*6)()
            try:
                rc=lib.create_service(C.byref(service),int(action=="green"),props)
                if rc:
                    self.last["create_status"]=int(rc)
                    continue
                bound=max(1,math.ceil(self.last["direct_s"]*1e9))
                rc=lib.serve(service,C.byref(j),int(action!="serial_event"),bound)
                if rc:
                    self.last["service_status"]=int(rc)
                    cp.cuda.runtime.deviceSynchronize()
                    continue
                complete,timeout,_,_,prefix=map(int,audit.get())
                if complete!=j.n: raise RuntimeError("incomplete service")
                self.last.update(used=action,replayed=j.n-prefix if timeout else 0)
                y=z["answer"]
                return (y[:,-1:] if j.first else y).get()
            finally:
                if service.value: lib.release_service(service)
        self.last["used"]="batch"
        return super().predict(data)


class _Fit(Study):
    def panel(self,key,recipe,all_heads=True,service=False,pre=None):
        z=pre if pre is not None else self.execute(recipe)
        models=learn.readouts(self.dev,z,self.fitrows(z["message"]),self.Y,self.fitrows,
                              z.j.width or 1,self.seed,self.classification,all_heads and not self.require_spikes)
        # The main commission compares the whole family. The constant and
        # independent-payload return periods are scientific controls only.
        self.report["architectures"][key]=dict(plan=z.p)
        for head,model in models.items():
            if self.require_spikes and head!="spiking": continue
            wait()
            start=perf_counter()
            result=self.dev.read(z,model)[self.fit:]
            if self.end: result=result[:,-1:]
            pred=result.get()
            elapsed=perf_counter()-start
            target=self.task["y"][self.fit:]
            mask=self.task["mask"][self.fit:]
            if self.end: target,mask=target[:,-1:],mask[:,-1:]
            if self.metric is not None:
                loss=float(self.metric(target,pred,mask))
            elif self.classification:
                loss=float(np.mean(target[mask].argmax(1)!=pred[mask].argmax(1)))
            else:
                loss=float(np.mean((target[mask].astype(float)-pred[mask])**2))
            # Both kernels processed the entire fitting/validation batch.
            # A caller requiring an online deadline must use a single-request
            # latency record instead of this throughput estimate.
            cost=(z.p["forward_s"]+elapsed)/self.count
            record=dict(id=key+"/"+head,val_loss=loss,latency_s=cost)
            self.candidates.append(record)
            if not math.isfinite(loss): continue
            if self.max_loss is not None and loss>self.max_loss: continue
            rank=(loss,cost) if self.max_loss is None else (cost,)
            if self.best is None or rank<self.best_key:
                self.best_key=rank
                self.best=Plan(self.dev,self.affine,recipe,model)
                self.best.shape=(self.t,self.d)
                self.best.name=record["id"]
        return z,models["spiking"]

    def ensemble(self,width):
        # Train only hypotheses that can be deployed. Hold the feedback
        # controller fixed while fitting the final response.
        tag="warp" if width==1 else "cta"+str(width)
        w=self.dev.w
        opts=dict(width=width,emit=self.emit,interval=self.interval,terminal=self.end)
        base,_=self.panel(tag+"_fixed",opts)
        alt=self.execute(dict(opts,weights=self.dev.weights_for(cp.ones(w,cp.bool_))))
        local,joint=learn.flags(self.fitrows(base["message"]),self.fitrows(alt["message"]),self.Y,width)
        del alt,base
        self.panel(tag+"_independent",dict(opts,weights=self.dev.weights_for(local)))
        self.panel(tag+"_views",dict(opts,filters=learn.views(w,width,self.t)))
        trained=dict(opts,weights=self.dev.weights_for(joint))
        z,model=self.panel(tag+"_joint",trained)
        assignment=learn.specialize(self.fitrows(z["message"]),self.fitrows(z["hidden"]),width)
        del z
        control=dict(trained,syn=model["syn"],assignment=assignment)
        if self.interval<self.t:
            self.panel(tag+"_return",dict(control,loop=2),False)
            self.panel(tag+"_dynamic",dict(control,loop=4))
            if 2*self.interval<self.t:
                self.panel(tag+"_return_sparse",dict(control,loop=2,interval=2*self.interval),False)
        small=min(self.dev.sms*width,w)
        if small<w: self.panel(tag+"_small",dict(opts,w=small))


def fit(x,y,*,family,seed,mask=None,max_loss=None,metric=None,
        require_spikes=False,device=None,fit_count=None):
    """One explicit full-family training commission on unfamiliar arrays.

    Return a reusable plan. max_loss requests fastest measured batch operation
    satisfying that validation bound. metric(y,pred,mask) is minimized. Pass
    chronological or group-blocked data in the desired training order. For
    user-provided grouping, set fit_count at the boundary.
    """
    x=np.ascontiguousarray(x,dtype=np.float32)
    y=np.ascontiguousarray(y,dtype=np.float32)
    if family not in {"end_class","regression","step_class"}: raise ValueError("family")
    if x.ndim!=3 or y.ndim!=3 or x.shape[:2]!=y.shape[:2] or not x.size or not y.size:
        raise ValueError("expected nonempty [records,ticks,channels]")
    n=len(x)
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class": mask[:,:-1]=False
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=x.shape[:2] or not mask.any(1).all(): raise ValueError("mask")
    if family=="end_class" and (mask[:,:-1].any() or not mask[:,-1].all()):
        raise ValueError("one terminal decision")
    data=dict(x=x,y=y,mask=mask,ntrain=n,private={},family=family)
    if fit_count is not None:
        if not 2<=fit_count<n: raise ValueError('fit_count')
        data['fit_count']=int(fit_count)
    start=perf_counter()
    trainer=_Fit(None,data,seed,device or Device(seed),{},lambda:None)
    trainer.metric=metric
    trainer.max_loss=max_loss
    trainer.require_spikes=require_spikes
    trainer.panel("connected",dict(width=0,emit=trainer.emit,interval=trainer.interval,terminal=trainer.end))
    for width in [1]+trainer.dev.widths(trainer.dev.w): trainer.ensemble(width)
    plan=trainer.best
    if plan is None: raise ValueError("no fitted model passed the validation contract")
    plan.evidence=trainer.candidates
    plan.fit_seconds=perf_counter()-start
    return plan
