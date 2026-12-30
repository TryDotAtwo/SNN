# SPDX-License-Identifier: Apache-2.0
"""Single-expert learning with routing, gains, reparameterization and warm starts."""
import json,sys,time,os,math
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from run3 import save,emit,world_for
from train3 import Problem,timed,optimize,choose_memory
from engine3 import Engine,MODES
from contacts3 import KINDS,ContactModel,Expert,verify_contacts,describe,prepare_start
import tasks3,review3

PANEL="c23bff5eb1a83d0b1ce866b6c7533a4017c5c0ba"
ARMS=KINDS+("warm_direct","warm_combined")

def execute(task,revision,parent,folder,finish,verify=True):
    begin=timed()
    folder=Path(folder);folder.mkdir(exist_ok=True)
    report_path=folder/(task+"-"+revision+".json")
    if report_path.exists():
        old=json.loads(report_path.read_text())
        if old["status"]=="complete":emit("completed",task);return
    else:old=None
    main=json.loads(Path(parent).read_text()) if Path(parent).is_file() else review3.read(PANEL,task,review3.MAIN)
    assert main["task"]==task and main["revision"]==review3.MAIN and main["status"]=="complete"
    seed=main["seed"]
    engine=Engine(seed,"build4")
    data,cut=tasks3.load(task,seed)
    n=data["ntrain"]
    p=Problem(engine,data["x"],data["y"],data["mask"],cut,seed,data["family"],increment=task=="forecast")
    # Hold the exact historical batch partition in this paired study, even
    # when the new executable could accommodate more simultaneous records.
    if main["source"]!=data["meta"]:raise ValueError("source changed")
    before=main["plan"]
    for k in ("fit","ticks","records","d","k","segment","decision_ticks","increment"):
        assert before[k]==p.description()[k],k
    p.batch,p.batches=before["batch"],before["batches_per_pass"]
    p.passes,p.updates=before["passes"],before["updates"]
    engine.configure(p.batch,p.t,p.end)
    p.centre_readout()
    layout=p.description()
    world=world_for(task,data)
    closed=world is not None and world[0]!=3
    def score(model,w,test=False,beta=None):
        u,v=(n,len(data["x"])) if test else (cut,n)
        x=data["x"][u:v]
        def group(live):
            return np.concatenate([model.predict(x[j:j+p.batch],w,world if live else None)
                                   for j in range(0,len(x),p.batch)])
        fit=group(False);trajectory=group(True) if closed else None
        stats,loss,beta=tasks3.evaluate_split(task,data,u,v,fit,trajectory,beta)
        if not math.isfinite(loss):raise ArithmeticError("nonfinite outcome")
        return dict(metrics=stats,loss=loss,beta=beta)
    def progress(tag,row):emit("curve",kind,row["step"],row["val_loss"],round(row["train_s"],4))
    def local(name):return folder/(task+"-"+revision+"-"+name+".npz")
    def record():
        rep["elapsed_s"]=timed()-begin+rep.get("prior_s",0.)
        save(report_path,rep)
    same=main["device"]["gpu"]==engine.profile["gpu"]
    schedule=choose_memory(main["rows"] if same else [],p.updates*len(ARMS))
    execution=MODES.index(schedule["action"])
    if old:
        assert old["task"]==task and old["revision"]==revision and old["plan"]==layout
        rep=old
        rep["prior_s"]=old["elapsed_s"]
        base=Expert.load(local("direct"),engine)
        start_val=rep["initial"]["val_loss"]
    else:
        rep=dict(task=task,revision=revision,parent=review3.MAIN,panel=PANEL,seed=seed,status="training",
                 source=data["meta"],plan=layout,device=engine.profile,same_gpu_model=same,
                 decision=schedule,rows=[],test_n=main["test_n"],validation_n=main["validation_n"])
        if verify:rep["adjoint"]=verify_contacts(p)
        # No parameters were published in the primary panel. Reconstruct its
        # selected direct BPTT checkpoint to give both warm arms the same model.
        ref=next(a for a in main["rows"] if a["method"]=="bptt")
        a=ContactModel(p,"direct")
        it=p.panels()
        start=timed()
        for _ in range(ref["best_step"]):loss=a.step(next(it))
        replay=timed()-start
        weights=a.copy_weights()
        val=score(a,weights)
        start_val=val["loss"]
        line=next(line for line in ref["curve"] if line["step"]==ref["best_step"])
        residual=float(loss)-line["last_batch_loss"]
        identical=residual==0 and start_val==ref["val_loss"]
        if identical:held=ref["test_loss"];metrics=ref["test"]
        else:
            fresh=score(a,weights,True,val["beta"]);held=fresh["loss"];metrics=fresh["metrics"]
        rep["initial"]=dict(method="direct",best_step=ref["best_step"],val_loss=start_val,
            best_train_s=ref["best_train_s"],replay_s=replay,last_batch_delta=residual,
            val_delta=start_val-ref["val_loss"],matched=identical,test_loss=held,test=metrics)
        emit("direct",task,identical,ref["best_step"],start_val,replay)
        base=Expert(p,weights,"direct")
        base.save(local("direct"))
        base=Expert.load(local("direct"),engine)
        if not all(x is None and y is None or x is not None and bool(cp.array_equal(x,y))
                   for x,y in zip(weights,base.weights)):raise ValueError("model roundtrip")
        record();del a,weights
    seen={r["method"] for r in rep["rows"]}
    for kind in ARMS:
        if kind in seen:continue
        if time.time()>=finish:raise TimeoutError("experiment deadline reached")
        warm=kind.startswith("warm_")
        model=ContactModel(p,kind.removeprefix("warm_"),execution,start=base if warm else None)
        out,model,w,val=optimize(p,execution,score,model=model,notify=progress,seconds=finish-time.time())
        if out["status"]!="work_complete":raise RuntimeError(out["status"])
        describe(out,model,w);out["method"]=kind
        out.update(warm=warm,accepted=not warm or val["loss"]<start_val)
        # Only one evaluation at the checkpoint selected from validation.
        held=score(model,w,True,val["beta"])
        out.update(test_loss=held["loss"],test=held["metrics"])
        export=Expert(p,w,kind)
        export.save(local(kind))
        rep["rows"].append(out)
        record()
        emit("result",task,kind,out["best_step"],out["val_loss"],out["test_loss"],out["train_s"])
        del model,export,w
    def pick(seq):
        # A tie preserves the earlier, already available model.
        return min(seq,key=lambda a:a["val_loss"])["method"]
    original=[rep["initial"]]
    rep["cold"]=pick(original+[r for r in rep["rows"] if not r["warm"]])
    rep["warm"]=pick(original+[r for r in rep["rows"] if r["warm"]])
    rep["selection"]=pick(original+rep["rows"])
    rep["status"]="complete"
    record()
    emit("done",task,rep["selection"],rep["elapsed_s"])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        execute(*sys.argv[1:5],float(sys.argv[5]),verify="--already-checked" not in sys.argv)
