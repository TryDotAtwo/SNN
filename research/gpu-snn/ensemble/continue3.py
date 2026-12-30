# SPDX-License-Identifier: Apache-2.0
"""Continuation of right-censored validation winners, using no test scores to schedule work."""
import math,time,json,sys
from pathlib import Path
import cupy as cp
import numpy as np
from threadpoolctl import threadpool_limits
from train3 import Problem,Model,MODES,Engine,timed,state_changes
from run3 import save,emit,world_for
import tasks3

def eligible(visible):
    groups=(("frozen","input"),MODES[2:])
    picks=[min((r for r in visible if r["method"] in tags),
               key=lambda r:(r["val_loss"],r["search_s"],r["method"])) for tags in groups]
    return [r["method"] for r in picks if r["best_step"]==r["steps"]]

def extend(p,source,method,score,finish):
    before=timed()
    k=MODES.index(method)
    implementation=MODES.index(source["implementation"])
    a=Model(p,k,implementation)
    if p.updates!=source["steps"]:raise ValueError("primary step budget not completed")
    old=p.updates
    # One Adam second-moment time constant. Inspect at doublings, with the
    # last point aligned to a complete pass. Stop on a non-improving block.
    target=math.ceil(1000/p.batches)*p.batches
    passes=p.passes
    p.passes=target//p.batches
    stream=p.panels()
    prev=0
    curve=[]
    loss=math.inf
    best=None
    stop="optimizer_horizon"
    subtotal=0.
    spent=0.
    k=old
    while k<=target:
        start=timed()
        for _ in range(prev,k):
            value=a.step(next(stream))
        elapsed=timed()-start
        subtotal+=elapsed
        weights=a.copy_weights()
        measure=score(a,weights)
        val=measure["loss"]
        row=dict(step=k,val_loss=val,last_batch_loss=float(value),train_s=subtotal,interval_train_s=elapsed)
        if prev==0:
            # No individual state was persisted. Confirm that the reconstructed
            # prefix is compatible before using its optimizer state.
            delta=float(value)-source["curve"][-1]["last_batch_loss"]
            row.update(prefix_loss_delta=delta,prefix_val_delta=val-source["curve"][-1]["val_loss"])
            if row["prefix_val_delta"]!=0 or delta!=0:
                raise RuntimeError(f"prefix mismatch {method} {row}")
            replay=elapsed
        else:spent+=elapsed
        curve.append(row)
        emit("extended",method,k,round(elapsed,5),val)
        if val<loss:
            loss=val;best=row,weights,measure
        else:
            stop="no_validation_gain"
            break
        if k>=target:break
        next_k=min(target,k*2)
        if time.time()+elapsed*(next_k-k)/(k-prev)>finish:
            stop="remaining_wall_budget"
            break
        prev,k=k,next_k
    p.passes=passes
    win,weights,metrics=best
    search=timed()-before
    if win["step"]>old:
        held=score(a,weights,metrics["beta"],True)
    else:held={"metrics":source["test"],"loss":source["test_loss"],"seconds":None}
    return dict(method=method,implementation=source["implementation"],curve=curve,stop=stop,
                replay_s=replay,additional_train_s=spent,search_s=search,best_step=win["step"],
                best_train_s=source["train_s"]+win["train_s"]-replay,val_loss=loss,
                test_loss=held["loss"],test=held["metrics"],val=metrics["metrics"],
                seconds_one=held["seconds"],changed=state_changes(p,weights))

def main(task,rev,source,path,finish):
    start=time.perf_counter()
    old=json.loads(Path(source).read_text())
    if old["status"]!="complete" or old["task"]!=task:raise ValueError("incomplete panel")
    visible=[{k:r[k] for k in ("method","val_loss","search_s","steps","best_step")} for r in old["rows"]]
    todo=eligible(visible)
    emit("continuations",task,todo)
    record=dict(task=task,revision=rev,parent=old["revision"],status="training",candidates=todo,rows=[])
    if todo:
        gpu=Engine(old["seed"])
        data,cut=tasks3.load(task,old["seed"])
        n=data["ntrain"]
        p=Problem(gpu,data["x"],data["y"],data["mask"],cut,old["seed"],data["family"],
                  increment=task=="forecast")
        if (p.description()!=old["plan"] or data["meta"]!=old["source"] or
            gpu.profile["gpu"]!=old["device"]["gpu"]):raise ValueError("continuation inputs")
        p.centre_readout()
        world=world_for(task,data)
        closed=world is not None and world[0]!=3
        def score(model,weights,beta=None,test=False):
            u,v=(n,len(data["x"])) if test else (cut,n)
            x=data["x"][u:v]
            def predict(z,roll=False):
                return model.predict(z,weights,world=world if roll else None)
            def group(roll=False):
                return np.concatenate([predict(x[i:i+p.batch],roll) for i in range(0,len(x),p.batch)])
            scores=group()
            traj=group(True) if closed else None
            metrics,loss,beta=tasks3.evaluate_split(task,data,u,v,scores,traj,beta)
            seconds=None
            if test:
                t=timed();predict(x[:1],closed);seconds=timed()-t
                if task=="symbol":
                    a=predict(x[:1],True).argmax(-1)
                    metrics.update(generated=int(a.size),distinct=int(np.unique(a).size))
            return dict(loss=loss,beta=beta,metrics=metrics,seconds=seconds)
        for name in todo:
            prev=next(r for r in old["rows"] if r["method"]==name)
            row=extend(p,prev,name,score,finish)
            record["rows"].append(row)
            save(path,record)
    record.update(status="complete",elapsed_s=time.perf_counter()-start)
    save(path,record)
    emit("done",[(r["method"],r["best_step"],r["test_loss"]) for r in record["rows"]])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main(sys.argv[1],sys.argv[2],sys.argv[3],Path(sys.argv[4]),float(sys.argv[5]))
