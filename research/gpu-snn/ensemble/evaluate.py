# SPDX-License-Identifier: Apache-2.0
"""Natural task outputs. The selector receives validation aggregates only."""
from time import perf_counter
import numpy as np
import cupy as cp
from scipy.special import logsumexp
from scipy.optimize import brentq
import address, audio_tasks, detection, events, physical, sources
from device import addr, World, wait

adapters=dict(image=sources,series=sources,forecast=physical,speech=audio_tasks,
              separation=audio_tasks,memory=address,anomaly=detection,control=physical,
              symbol=sources,events=events)


def subset(task,a,b):
    out={k:task[k][a:b] for k in ("x","y","mask")}
    p=task["private"]
    if "episodes" in p: p=dict(p,test=p["episodes"][a:b])
    return dict(out,ntrain=0,private=p)


def temperature(y,z):
    # Fit one nonnegative inverse temperature on validation symbols.
    a=z.astype(np.float64)
    a-=a.max(1,keepdims=True)
    target=float((y*a).sum())
    def d(t):
        b=np.exp(t*a)
        return float(((b*a).sum(1)/b.sum(1)).sum())-target
    if d(0.)>=0.: return 0.
    upper=1.
    while d(upper)<0 and upper<1./np.finfo(np.float32).eps: upper*=2
    return float(brentq(d,0.,upper)) if d(upper)>0 else upper


def evaluate(name,task,fit,scores,trajectory=None):
    n=task["ntrain"]
    if not np.isfinite(scores).all(): raise RuntimeError("nonfinite predictions")
    result={}
    beta=None
    for split,a,b in (("val",fit,n),("test",n,len(task["x"]))):
        part=subset(task,a,b)
        z=scores[a-fit:b-fit]
        if task["family"]=="end_class":
            z=z[:,-1]
            y=part["y"][:,-1]
        else:
            y=part["y"][part["mask"]]
            z=z[part["mask"]]
        if task["family"]=="regression":
            loss=float(np.mean((y-z)**2,dtype=np.float64))
            metrics=dict(teacher_mse=loss)
        else:
            truth=y.argmax(1)
            pred=z.argmax(1)
            correct=int((truth==pred).sum())
            loss=1.-correct/len(y)
            metrics=dict(accuracy=1.-loss,correct=correct,decisions=len(y))
        if name=="symbol":
            if beta is None: beta=temperature(y,z)
            logit=beta*z.astype(np.float64)
            loss=float(np.mean(logsumexp(logit,axis=1)-logit[np.arange(len(y)),truth])/np.log(2))
            metrics.update(bits_per_symbol=loss,inv_temperature=beta)
        if name in ("speech","separation","anomaly"):
            metrics.update(adapters[name].metrics(name,part,scores[a-fit:b-fit]))
            if name=="speech": loss=metrics["digit_error_rate"]
            if name=="separation": loss=-metrics["si_sdri_db"]
            if name=="anomaly":
                hits=metrics["detected"]
                denom=2*hits+metrics["missed"]+metrics["false_alarms"]
                loss=1.-2*hits/denom if denom else 0.
                metrics["event_f1"]=1.-loss
        if name in ("forecast","control"):
            if trajectory is None: raise ValueError("missing closed trajectory")
            u=trajectory[a-fit:b-fit]
            metrics.update(physical.metrics(name,part,u))
            if name=="forecast":
                loss=metrics["state_rmse"]
                steps=np.unique(np.r_[1,2**np.arange(int(np.log2(u.shape[1]))+1),u.shape[1]])
                metrics["raw_horizon_rmse"]={str(i):float(np.sqrt(((u[:,i-1].astype(float)-
                                        part["y"][:,i-1])**2).sum(1).mean())) for i in steps}
            else: loss=metrics["cost"]
        result[split]=metrics
        result[split+"_loss"]=float(loss)
    return result


def simulate(device,name,task,fit,x,affine,recipe,model):
    """Feedback can alter subsequent observations. Only the initial state is read."""
    if name not in ("control","forecast","symbol"): return None,{}
    total=len(x)-fit if name!="symbol" else 1
    p=task["private"]
    if name=="control":
        law=np.concatenate([p["A"].ravel(),p["B"].ravel(),p["P"].ravel(),[p["limit"]]])
        kind=2
    elif name=="forecast":
        law=np.r_[physical.CENTER,physical.RADIUS]
        kind=1
    else:
        law=None
        kind=3
    wait()
    start=perf_counter()
    fresh=cp.empty_like(x[fit:fit+total])
    fresh[:,0]=x[fit:fit+total,0]
    state=cp.asarray(np.ascontiguousarray(task["x"][fit:fit+total,0]))
    project=cp.tanh(affine[:-1]+affine[-1]) if kind==3 else affine
    law=cp.asarray(law,dtype=cp.float64) if law is not None else None
    world=World(addr(project),addr(law),addr(state),kind,state.shape[1])
    z=device.job(fresh,force_pages=True,**recipe)
    read=device.predict(z,model)
    z.bind("syn",recipe.get("syn"))
    device.page(z,read,world)
    out=z["answer"].get()
    elapsed=perf_counter()-start
    details=dict(trajectory_s=elapsed,trajectory_records=total,
                 trajectory_per_decision_s=elapsed/(total*z.j.t),trajectory_live=z.p["page_live"])
    if kind==3:
        generated=out[0].argmax(-1)
        details.update(generated_length=len(generated),generated_distinct=len(np.unique(generated)),
                       generated_matches=int((generated==task["y"][fit].argmax(-1)).sum()))
        return None,details
    return out,details
