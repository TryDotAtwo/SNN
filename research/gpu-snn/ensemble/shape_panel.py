# SPDX-License-Identifier: Apache-2.0
"""Recover missing single-request metrics for the already selected models only."""
import sys,time,json,math
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from engine3 import Engine
from run3 import save,emit,TASKS
from cells import REFERENCE,Plan
from contacts3 import Expert
from cell_panel import Dataset,one_fit,check_time
from peer_run import make,fit,reload_private,store_private
from peer_service import PeerBound
from peers import NAMES
import peer_summary as archives
import tasks3

SOURCE="21502c401c1e3e2fb368a26a4c574d678e57b937"
CODE="2dc8244610970bce35b4e4269a60c3a851bed903"
BASE=REFERENCE.name

def shortlist(name):
    archives.BASE="/research/gpu-snn/ensemble/generation5/"
    prev=archives.read(SOURCE,"neuron_summary",CODE)["tasks"][name]
    # Only identities fixed by prior validation and timing, no test scores.
    choices={k:prev["selected"][k]["name"] for k in ("base","single_both","batch_both","any")}
    choices["peer"]=prev["earlier"]["peer"]["method"]
    if choices["base"]!=BASE or choices["peer"] not in NAMES:raise ValueError("family")
    return choices

def prepare(ds,model,w,b,world,calls):
    if getattr(model,"hierarchy_service",False):
        return model.bind(b,world)
    if w is None:
        svc=model.prepare(b,world,remaining=calls)
        if svc.path!="resident":raise ValueError("unexpected fallback "+svc.reason)
    else:
        svc=PeerBound(model,w,b,world)
        svc.raw.fill(0);svc.capture()
    return svc

def profile(ds,models,b,live,test,finish,betas=None,*,reference=BASE):
    if reference not in models:raise ValueError("missing timing reference")
    u,v=(ds.n,len(ds.d["x"])) if test else (ds.cut,ds.n)
    n=v-u;count=math.ceil(n/b)
    world=ds.world if live else None
    x=ds.d["x"]
    keys=list(models);times={};pred={};bound={};setup={}
    def packet(i):
        a=x[i:min(v,i+b)]
        if len(a)<b:a=np.pad(a,((0,b-len(a)),(0,0),(0,0)))
        if live:a=a.copy();a[:,1:]=0
        return np.ascontiguousarray(a,dtype=np.float32)
    for k,(model,w) in models.items():
        check_time(finish);t=time.perf_counter()
        s=bound[k]=prepare(ds,model,w,b,world,count)
        first=s.predict(packet(u))
        setup[k]=time.perf_counter()-t
        pred[k]=np.empty((n,*first.shape[1:]),first.dtype)
        times[k]=np.zeros(count,np.int64)
    # One call per distinct real request and model. Rotate the first model.
    for i,j in enumerate(range(u,v,b)):
        check_time(finish)
        a=packet(j);off=i%len(keys)
        for k in keys[off:]+keys[:off]:
            infer=bound[k].predict
            begin=time.perf_counter_ns();z=infer(a);times[k][i]=time.perf_counter_ns()-begin
            part=pred[k][j-u:j-u+b];part[:]=z[:len(part)]
    out={}
    for k,z in pred.items():
        if not np.isfinite(z).all():raise ArithmeticError("endpoint")
        metrics={}
        if live and ds.name=="symbol":loss=beta=None
        else:
            # In closed control and forecasting only the trajectory metric is used.
            metrics,loss,beta=tasks3.evaluate_split(ds.name,ds.d,u,v,z,z if live else None,
                None if betas is None else betas[k])
        if live:metrics.pop("teacher_mse",None)
        a=times[k];r=a/times[reference]
        # Exact sensitivity of the sign of the median when one request is removed.
        sorted_r=np.sort(r)
        omit=[float(np.median(sorted_r[:-1])),float(np.median(sorted_r[1:]))] if count>1 else None
        out[k]=dict(loss=loss,beta=beta,calls=count,records=n,batch=b,setup_s=setup[k],
            mean_us=float(a.mean()/1000),median_us=float(np.median(a)/1000),
            ratio=float(np.median(r)),omit_one=omit,elapsed_s=float(a.sum()/1e9),
            earlier_or_equal=int((r<=1.).sum()))
        if getattr(models[k][0],"hierarchy_service",False):
            svc=bound[k]
            out[k].update(metrics=metrics,lower=svc.bank.profile,
                          workspace_pool_bytes=svc.pool.total_bytes(),
                          state_exchange_bytes=svc.state_transfer(),
                          period=models[k][0].period,hidden=svc.model.h,
                          upper_threads=svc.model.cta(b)[1][0],
                          lower_cells=1984*svc.bank.n)
    return out,pred

def measure(ds,models,test,finish,valid=None,*,reference=BASE):
    result={}
    for live in ([False,True] if ds.name=="symbol" else [bool(ds.world)]):
        mode="generate" if live and ds.name=="symbol" else "quality"
        first=None
        for b in sorted({1,ds.q.batch}):
            slot=mode+"_"+str(b)
            beta={k:v["beta"] for k,v in valid[slot].items()} if valid else None
            stats,pred=profile(ds,models,b,live,test,finish,beta,reference=reference)
            result[slot]=stats
            if first is None:first=pred
            else:
                for k,z in pred.items():
                    a=first[k]
                    row=stats[k]
                    row["different_records"]=int(np.any(z!=a,axis=(1,2)).sum())
                    row["max_abs"]=float(np.abs(z-a).max())
                    if ds.q.cls:
                        changes=z.argmax(-1)!=a.argmax(-1)
                        if not ds.q.end:
                            mask=ds.d["mask"][ds.n:] if test else ds.d["mask"][ds.cut:ds.n]
                            changes &= mask
                        row["records_changing_class"]=int(changes.any(axis=1).sum())
            del pred
        del first
    return result

def main(name,rev,folder,finish):
    if name not in TASKS:raise ValueError(name)
    root=Path(folder);finish=float(finish);task="shape_"+name
    dest=root/(task+"-"+rev+".json");folder=root/("private-"+task+"-"+rev)
    folder.mkdir(mode=0o700,exist_ok=True)
    if dest.exists():
        d=json.loads(dest.read_text())
        if d["status"]=="complete":
            from checkpoint_bundle import package
            package(root,task,rev)
            return
    else:
        d=dict(task=task,status="training",revision=rev,source=SOURCE,seed=42,
               choices=shortlist(name),fits={},elapsed_s=0.)
    start=time.monotonic();offset=d["elapsed_s"]
    def record():
        d["elapsed_s"]=offset+time.monotonic()-start
        save(dest,d)
    check_time(finish)
    g=Engine(d["seed"],"cell_build",study=True)
    ds=Dataset(name,d["seed"],Engine(d["seed"],"warp_build"),g)
    d.update(gpu=g.profile["gpu"],plan=ds.q.description(),validation_n=ds.nval)
    models={}
    for k in dict.fromkeys(d["choices"].values()):
        check_time(finish);f=folder/(k+".npz")
        if k in NAMES:
            m=make(ds.original,k);m.centre_readout()
            if k not in d["fits"]:
                r,w=fit(ds.original,k,m,lambda a,b,_:ds.evaluate(a,b),finish)
                store_private(f,m,w,k);d["fits"][k]=r;record()
            models[k]=(m,reload_private(f,m,k))
        else:
            if k not in d["fits"]:
                d["fits"][k]=one_fit(ds,Plan.read(k),folder,finish);record()
            models[k]=(Expert.load(f,g),None)
        emit("ready",name,k,d["fits"][k]["val_loss"])
    if "valid" not in d:
        d["valid"]=measure(ds,models,False,finish)
        d["picks"]={}
        for slot,rows in d["valid"].items():
            if not slot.startswith("quality_"):continue
            allowed=[k for k,r in rows.items() if k not in NAMES and
                (k==BASE or (r["omit_one"] is not None and max(r["omit_one"])<=1))]
            d["picks"][slot]=min(allowed,key=lambda k:(rows[k]["loss"],rows[k]["mean_us"],k))
        d["status"]="frozen";record()
    d["test_n"]=ds.unlock()
    d["test"]=measure(ds,models,True,finish,d["valid"])
    d["status"]="complete";record()
    from checkpoint_bundle import package
    package(root,task,rev)
    emit("complete",name,d["picks"],round(d["elapsed_s"],2))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
