# SPDX-License-Identifier: Apache-2.0
"""Precommitted task-wise comparison, independent splits and aggregate outputs."""
import contextlib,json,math,os,sys,time,gc
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from run3 import save,emit,world_for,TASKS
from train3 import timed,Problem
from contacts3 import ContactModel,Expert
from engine3 import Engine,N,P,F
from peers import NAMES,WARP,Peer,EventProblem
from peer_service import measure
import native_events,tasks3,choice

def check_time(finish):
    if time.time()>=finish:raise TimeoutError("experiment deadline")

def external(name):return name not in NAMES+WARP

def make(p,name):
    if name in WARP:return ContactModel(p,name,2)
    if name in NAMES:return Peer(p,name)
    from reference_snn import External
    return External(p,name)

def size(p,m,name):
    if name in WARP:
        k=P+p.head.size+p.encoder.size
        return dict(inference_parameters=k+(0 if m.gain is None else m.gain.size),
                    train_parameters=k+sum(x.size for x in m.extra.values()),neurons=N,
                    state="hybrid_fp16",family="warp")
    if name in NAMES:
        return dict(inference_parameters=m.count,train_parameters=m.count,neurons=m.h,
             state="float32",family="peer",recurrent=m.rec,adaptive=m.adapt,
             threads=m.cta(p.batch)[1][0],registers=m.fwd.attributes["num_regs"],
             local_bytes=m.fwd.attributes["local_size_bytes"])
    return dict(inference_parameters=m.count,train_parameters=m.count,neurons=m.h,
                state="float32",family="library",library=m.meta)

def store_private(file,m,w,name):
    # Local temporary model, never selected for the results archive.
    if external(name):
        import torch
        torch.save(w,file)
    else:
        data={"w%d"%i:cp.asnumpy(v) for i,v in enumerate(w) if v is not None}
        if name in NAMES:data.update(centre=m.centre.get())
        with open(file,"wb") as f:np.savez(f,**data)

def reload_private(file,m,name):
    if external(name):
        import torch
        return torch.load(file,map_location="cuda",weights_only=True)
    with np.load(file,allow_pickle=False) as z:
        if name in NAMES:m.centre=cp.asarray(z["centre"])
        return tuple(cp.asarray(z["w%d"%i]) if "w%d"%i in z else None
                     for i in range(4 if name in NAMES else 5))

@contextlib.contextmanager
def same_states(name,seed):
    # Isolate independent random initial states at evaluation from training.
    if not external(name):yield;return
    import torch
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        yield

def native_test(m,w,name,src,start,batch,seed,shuffle=False):
    n=len(src)-start
    y=src.y[start:]
    guesses=[]
    perm=cp.asarray(np.random.default_rng(seed).permutation(src.t)) if shuffle else None
    with same_states(name,seed):
        for i in range(start,len(src),batch):
            x=src[i:i+batch]
            if shuffle:x=cp.ascontiguousarray(x[:,perm,:])
            z=m.predict(x,w)
            if not np.isfinite(z).all():raise ArithmeticError("nonfinite logits")
            guesses.append(z[:,-1].argmax(1))
    ok=(np.concatenate(guesses)==y)
    if len(ok)!=n:raise ValueError("record count")
    correct=int(ok.sum())
    metrics=dict(accuracy=correct/n,correct=correct,decisions=n)
    return dict(metrics=metrics,loss=1.-correct/n,beta=None),ok

def fit(p,name,m,score,finish):
    curve=[];best=None;steps=0;count=0;duration=0.
    checkpoint=p.batches
    clock=start=timed()
    for step,ids in enumerate(p.panels(),1):
        loss=m.step(ids)
        count+=len(ids)
        if step<checkpoint and step<p.updates:continue
        stop=timed()
        check_time(finish)
        seconds=stop-clock;duration+=seconds
        last=float(loss)
        if not math.isfinite(last):raise ArithmeticError("nonfinite training "+name)
        w=m.copy_weights()
        v=score(m,w,name)
        if not math.isfinite(v["loss"]):raise ArithmeticError("nonfinite validation "+name)
        row=dict(step=step,records=count,last_batch_loss=last,train_s=duration,
                 interval_train_s=seconds,elapsed_s=timed()-start,val_loss=v["loss"])
        if external(name) and m.scheduler is not None:
            m.scheduler.step(v["loss"])
            row["next_lr"]=m.optim.param_groups[0]["lr"]
        curve.append(row)
        if best is None or v["loss"]<best[0]["val_loss"]:best=row,w,v
        emit("curve",name,step,round(v["loss"],7),round(duration,4))
        if step==p.updates:break
        if external(name) and m.scheduler is not None:checkpoint=step+p.batches
        else:checkpoint=min(2*step,p.updates)
        steps=step
        clock=timed()
    row,w,v=best
    out=dict(method=name,status="trained",steps=step,train_records=count,train_s=duration,
         records_per_second=count/duration,search_s=timed()-start,curve=curve,
         best_step=row["step"],best_train_s=row["train_s"],best_observed_s=row["elapsed_s"],
         val_loss=v["loss"],val=v["metrics"],beta=v["beta"],buffers_bytes=m.peak,
         cupy_live_observed_bytes=m.live,**size(p,m,name))
    return out,w

def raw_timing(m,w,x,nval):
    stats=[]
    for b in sorted({1,len(x)}):
        a=x[:b].copy()
        m.predict(a,w)
        n=math.ceil(nval/b) if b!=1 else math.ceil(math.sqrt(nval))
        ts=[]
        for _ in range(n):
            before=timed()
            m.predict(a,w)
            ts.append(timed()-before)
        stats.append(dict(batch=b,calls=n,host_mean_s=float(np.mean(ts)),
                       host_median_s=float(np.median(ts)),host_min_s=min(ts),host_max_s=max(ts)))
    return dict(kind="eager_external",records=stats)

def execute(task,revision,folder,finish,seed=42):
    begin=timed();check_time(finish)
    folder=Path(folder);folder.mkdir(exist_ok=True)
    path=folder/(task+"-"+revision+".json")
    old=json.loads(path.read_text()) if path.is_file() else None
    if old and old["status"]=="complete":emit("completed",task);return
    private=folder/("private-"+task+"-"+revision)
    private.mkdir(mode=0o700,exist_ok=True)
    gpu=Engine(seed,"warp_build")
    native=task in native_events.NAMES
    stamp=timed()
    extras=()
    if native:
        from reference_snn import NATIVE
        extras=NATIVE[task]
        source=native_events.EventMatrix(task,"train",seed)
        n=len(source);cut=source.cut
        meta=source.meta
        data_s=timed()-stamp
        p=EventProblem(gpu,source,seed)
        world=None
        def score(m,w,name):return native_test(m,w,name,source,cut,p.batch,seed)[0]
        def example():return source[cut:min(n,cut+p.batch)].get()
    else:
        if task not in TASKS:raise ValueError("task")
        data,cut=tasks3.load(task,seed)
        data_s=timed()-stamp
        n=data["ntrain"];meta=data["meta"]
        p=Problem(gpu,data["x"],data["y"],data["mask"],cut,seed,data["family"],increment=task=="forecast")
        world=world_for(task,data)
        def score(m,w,name,test=False,beta=None):
            u,v=(n,len(data["x"])) if test else (cut,n)
            x=data["x"][u:v]
            def group(live):
                return np.concatenate([m.predict(x[j:j+p.batch],w,world if live else None)
                                      for j in range(0,len(x),p.batch)])
            pred=group(False)
            closed=group(True) if world and world[0]!=3 else None
            stats,loss,beta=tasks3.evaluate_split(task,data,u,v,pred,closed,beta)
            if not math.isfinite(loss):raise ArithmeticError("invalid task score")
            return dict(metrics=stats,loss=loss,beta=beta)
        def example():return data["x"][cut:min(n,cut+p.batch)]
    start_centre=timed()
    p.centre_readout()
    centre_s=timed()-start_centre
    plan=p.description()
    all_methods=NAMES+WARP+extras
    emit("setup",task,gpu.profile["gpu"],plan,round(data_s,3))
    if old:
        if any(old[k]!=v for k,v in [("task",task),("revision",revision),("source",meta),
                                    ("seed",seed),("plan",plan)]):raise ValueError("resume mismatch")
        rep=old;rep["prior_s"]=rep["elapsed_s"]
    else:
        rep=dict(task=task,revision=revision,seed=seed,status="training",source=meta,
             data_s=data_s,centre_s=centre_s,plan=plan,device=gpu.profile,rows=[],validation_n=n-cut)
    def record():
        rep["elapsed_s"]=timed()-begin+rep.get("prior_s",0.)
        save(path,rep)
    if task=="shd" and "oracle" not in rep:
        from reference_snn import verify
        rep["oracle"]=verify(p)
        emit("oracle",rep["oracle"])
    record()
    for name in all_methods:
        if any(r["method"]==name for r in rep["rows"]):continue
        check_time(finish)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        start=timed()
        m=make(p,name)
        if name in NAMES:m.centre_readout()
        init=timed()-start
        r,w=fit(p,name,m,score,finish)
        r["model_setup_s"]=init
        store_private(private/name,m,w,name)
        rep["rows"].append(r)
        record();del m,w
        emit("trained",task,name,r["best_step"],r["val_loss"],r["train_s"])
    rows=rep["rows"]
    for r in rows:
        if "service" in r:continue
        check_time(finish)
        name=r["method"]
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
        m=make(p,name);w=reload_private(private/name,m,name)
        a=example()
        r["service"]=raw_timing(m,w,a,n-cut) if external(name) else measure(m,w,name,a,world,n-cut)
        record();del m,w,a
    def select(family):
        options=[dict(id=r["method"],val_loss=r["val_loss"],
                    latency_s=r["service"]["records"][0]["host_median_s"])
                 for r in rows if r["family"]==family]
        return choice.decide(options,n-cut)
    rep["selection"]={k:select(k) for k in (["warp","peer","library"] if extras else ["warp","peer"])}
    rep["status"]="frozen";record()
    emit("frozen",task,{k:r["choice"] for k,r in rep["selection"].items()})
    if native:
        check_time(finish);stamp=timed()
        test=native_events.EventMatrix(task,"test",seed)
        rep.update(test_n=len(test),test_source=test.meta,test_data_s=timed()-stamp)
        correct={}
    else:rep["test_n"]=len(data["x"])-n
    for r in rows:
        check_time(finish)
        name=r["method"]
        if "test" in r and not native:continue
        m=make(p,name);w=reload_private(private/name,m,name)
        stamp=timed()
        if native:
            result,ok=native_test(m,w,name,test,0,p.batch,seed)
            correct[name]=ok
            shifted,shuffled=native_test(m,w,name,test,0,p.batch,seed,True)
            r.update(permuted=shifted["metrics"],order_lost=int((ok&~shuffled).sum()),
                     order_gained=int((~ok&shuffled).sum()))
        else:result=score(m,w,name,True,r["beta"])
        r.update(test=result["metrics"],test_loss=result["loss"],test_s=timed()-stamp,status="complete")
        emit("test",task,name,r["test_loss"])
        record();del m,w
    if native:
        rep["paired"]={}
        a=correct[rep["selection"]["warp"]["choice"]]
        for key in ("peer","library"):
            b=correct[rep["selection"][key]["choice"]]
            rep["paired"][key]=dict(only_warp=int((a&~b).sum()),only_other=int((~a&b).sum()),
                                     both=int((a&b).sum()),neither=int((~a&~b).sum()))
    rep["status"]="complete"
    record()
    emit("done",task,rep["elapsed_s"])

if __name__=="__main__":
    with threadpool_limits(limits=1):execute(*sys.argv[1:4],float(sys.argv[4]))
