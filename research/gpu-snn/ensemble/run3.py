# SPDX-License-Identifier: Apache-2.0
"""Single-worker entry point for the ten parallel one-warp experiments."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
import tasks3,physical
from engine3 import Engine,F,N,MODES,verify,sync
from train3 import Problem,Model,timed,optimize

TASKS="image series forecast speech separation memory anomaly control symbol events".split()

def plain(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))

def emit(*a):print(*a,flush=True)

def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,default=plain,sort_keys=True,allow_nan=False))
    tmp.replace(path)

def world_for(task,data):
    if task=="control":
        q=data["private"]
        law=np.r_[q["A"].ravel(),q["B"].ravel(),q["P"].ravel(),q["limit"]]
        return 2,cp.asarray(law,cp.float64)
    if task=="forecast":return 1,cp.asarray(np.r_[physical.CENTER,physical.RADIUS],cp.float64)
    if task=="symbol":return 3,None
    return None

def run(args):
    begin=time.perf_counter()
    task=args.task
    report=dict(task=task,revision=args.revision,seed=args.seed,status="setup",rows=[])
    def record():
        report["elapsed_s"]=time.perf_counter()-begin+report.get("prior_s",0.)
        save(args.out,report)
    gpu=Engine(args.seed)
    report["device"]=gpu.profile
    emit("device",gpu.profile["gpu"],gpu.profile["layout"][0])
    stamp=timed()
    data,cut=tasks3.load(task,args.seed)
    n=data["ntrain"]
    hold=len(data["x"])-n
    report.update(data_s=timed()-stamp,source=data["meta"],test_n=hold,validation_n=n-cut)
    stamp=timed()
    # In free forecasting learn increments as does the compact comparator.
    p=Problem(gpu,data["x"],data["y"],data["mask"],cut,args.seed,data["family"],
              increment=task=="forecast")
    report["plan"]=p.description()
    report["device"]=gpu.profile
    report["prepare_s"]=timed()-stamp
    if args.resume:
        old=json.loads(args.resume.read_text())
        if not all(report[k]==old[k] for k in ("task","source","seed","plan")):
            raise ValueError("different experiment")
        if report["device"]["gpu"]!=old["device"]["gpu"]:raise ValueError("device changed")
        if old["revision"]!=args.revision and old["revision"]!=args.compatible:
            raise ValueError("identify unchanged prefix")
        report.update(rows=old["rows"],prior_s=old["elapsed_s"],
                      previous=dict(revision=old["revision"],completed=len(old["rows"])))
        for key in ("compact","batching"):
            if key in old:report[key]=old[key]
    report["status"]="checking"
    record()
    a=timed()
    report["check"]=verify(gpu,p.initial_projection(2))
    report["check_s"]=timed()-a
    emit("checked",task,report["check"],report["plan"])
    start=timed()
    p.centre_readout()
    report["center_fit_s"]=timed()-start
    world=world_for(task,data)
    interacting=world is not None and world[0]!=3
    record()
    if "compact" not in report:
        raw=tasks3.compact(task,data,cut,args.seed)
        report["compact"]=raw
        emit("compact",task,raw["val_loss"],raw["test_loss"])
        record()
    if "batching" not in report:
        # Identical initial weights, no optimizer step. The normal training
        # screen below also includes updates and real epoch boundaries.
        model=Model(p,2)
        sample=cp.arange(p.batch,dtype=cp.int32)
        init=timed()
        model.step(sample,update=False)
        model.step(sample[:1],update=False)
        ready=timed()
        model.step(sample[:1],update=False)
        once=timed()
        model.step(sample,update=False)
        done=timed()
        report["batching"]=dict(warmup_s=ready-init,one_s=once-ready,replicas=len(sample),
                                many_s=done-once,rate_ratio=len(sample)*(once-ready)/(done-once))
        del model
        record()

    def score(model,weights,start,end,beta=None,detail=False):
        def predict(x,closed=False):
            return model.predict(x,weights,world=world if closed else None)
        x=data["x"][start:end]
        def predict_group(closed=False):
            return np.concatenate([predict(x[i:i+p.batch],closed) for i in range(0,len(x),p.batch)])
        before=timed()
        if interacting:
            traj=predict_group(True)
            elapsed=timed()-before
            scores=predict_group()
        else:
            traj=None
            scores=predict_group()
            elapsed=timed()-before
        metrics,loss,beta=tasks3.evaluate_split(task,data,start,end,scores,traj,beta)
        result=dict(metrics=metrics,loss=loss,beta=beta)
        if detail:
            a=timed()
            single=predict(x[:1],interacting)
            first=timed()-a
            match=traj[:1] if interacting else scores[:1]
            result.update(one_s=first,batch_s=elapsed,per_record_s=elapsed/len(x),
                          first_max_abs_delta=float(np.abs(single-match).max()))
            if p.cls:
                result["first_decision_differences"]=int((single.argmax(-1)!=match.argmax(-1)).sum())
            if task=="symbol":
                before=timed()
                gen=predict(x[:1],True).argmax(-1)
                result["generation"]=dict(seconds=timed()-before,generated=gen.size,
                     distinct=int(np.unique(gen).size),
                     matches=int((gen[0]==data["y"][start].argmax(-1)).sum()))
        return result
    def validate(model,weights):return score(model,weights,cut,n)
    def progress(name,row):emit("curve",name,row["step"],round(row["train_s"],5),row["val_loss"])
    report["status"]="training"
    completed={r["method"] for r in report["rows"]}
    for index,name in enumerate(MODES):
        if name in completed:continue
        budget=None
        if args.finish:
            remain=args.finish-time.time()
            if remain<=0:raise RuntimeError("training window expired")
            budget=remain/(len(MODES)-len(report["rows"]))
        out,model,weights,val=optimize(p,index,validate,rows=report["rows"],seconds=budget,notify=progress)
        test=score(model,weights,n,len(data["x"]),val["beta"],True)
        out.update(test_loss=test.pop("loss"),test=test.pop("metrics"),inference=test)
        report["rows"].append(out)
        record()
        del model,weights
        emit("result",task,name,out["steps"],out["best_step"],out["test_loss"],out["train_s"])
    report["status"]="complete"
    # No access to test performance in the selection function.
    pick=lambda seq:min(seq,key=lambda r:(r["val_loss"],r["search_s"],r["method"]))["method"]
    report["selection"]=dict(all=pick(report["rows"]),trained=pick(
         [r for r in report["rows"] if r["method"] not in ("input","frozen")]))
    report["allocator_reserved_end"]=cp.get_default_memory_pool().total_bytes()
    record()
    emit("complete",task,report["selection"],report["elapsed_s"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=TASKS)
    parser.add_argument("--revision",required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--compatible")
    parser.add_argument("--finish",type=float,help="absolute training deadline in seconds since epoch")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
