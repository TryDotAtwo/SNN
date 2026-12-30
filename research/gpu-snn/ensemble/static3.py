# SPDX-License-Identifier: Apache-2.0
"""Price the extra freedom of per-cell thresholds and leaks against fixed LIF."""
import json,sys,time,math
from pathlib import Path
import cupy as cp
import numpy as np
from threadpoolctl import threadpool_limits
import tasks3
from run3 import world_for,emit,save
from bench_resident3 import TRAIN,serving
from train3 import Problem,timed,optimize
from contacts3 import Engine,Expert,ContactModel,STATIC,describe,MODES

def run(task,rev,folder,deadline,public):
    root=Path(folder)
    path=root/(task+"-"+rev+".json")
    old=json.loads((root/(task+"-"+TRAIN+".json")).read_text())
    if old["status"]!="complete" or old["revision"]!=TRAIN:raise ValueError("incomplete comparison")
    begin=timed()
    engine=Engine(old["seed"],"build4")
    data,cut=tasks3.load(task,old["seed"]);n=data["ntrain"]
    if old["source"]!=data["meta"] or old["device"]["gpu"]!=engine.profile["gpu"]:
        raise ValueError("incompatible comparison")
    p=Problem(engine,data["x"],data["y"],data["mask"],cut,old["seed"],data["family"],increment=task=="forecast")
    orig=old["plan"]
    p.batch,p.batches=orig["batch"],orig["batches_per_pass"]
    p.passes,p.updates=orig["passes"],orig["updates"]
    engine.configure(p.batch,p.t,p.end);p.centre_readout()
    if p.description()!=orig:raise ValueError("changed training layout")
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

    rpt=dict(task=task,revision=rev,parent=TRAIN,static_panel=True,status="running",
             gpu=engine.profile["gpu"],rows=[],serve=[])
    if path.exists():
        rpt=json.loads(path.read_text())
        if rpt["status"]=="complete":emit("done",task);return
    elif public and (root/(task+"-c61747df10b11f2c959e57033d596540b23586d5.json")).exists():
        # Only the final public check changed. The optimizer and benchmark
        # already completed. Preserve them and identify their original revision.
        prior=json.loads((root/(task+"-c61747df10b11f2c959e57033d596540b23586d5.json")).read_text())
        if (prior["task"]!=task or prior["parent"]!=TRAIN or prior["revision"]!="c61747df10b11f2c959e57033d596540b23586d5" or
            [r["method"] for r in prior["rows"]]!=list(STATIC) or len(prior["serve"])!=1):
            raise ValueError("incompatible resume")
        rpt=dict(prior,revision=rev,previous=prior["revision"])
    completed={r["method"] for r in rpt["rows"]}
    impl=MODES.index(old["decision"]["action"])
    for kind in STATIC:
        if kind in completed:continue
        if time.time()>=deadline:raise TimeoutError("deadline")
        m=ContactModel(p,kind,impl)
        def progress(_,row):emit("curve",kind,row["step"],row["val_loss"])
        result,m,w,val=optimize(p,impl,score,model=m,notify=progress,seconds=deadline-time.time())
        if result["status"]!="work_complete":raise RuntimeError("incomplete optimizer")
        describe(result,m,w)
        if result["changed"]["threshold"] or result["changed"]["leak"]:raise ArithmeticError("changed constants")
        actual=score(m,w,True,val["beta"])
        result.update(test=actual["metrics"],test_loss=actual["loss"])
        Expert(p,w,kind).save(root/(task+"-"+rev+"-"+kind+".npz"))
        rpt["rows"].append(result);save(path,rpt)
        emit("result",task,kind,result["test_loss"],result["train_s"])
        del w,m
    # Both static arms have the same compiled inference layout. Measure one by
    # validation even if the individually trainable model scores higher.
    name=min(rpt["rows"],key=lambda r:r["val_loss"])["method"]
    rpt["selection"]=name
    model_path=root/(task+"-"+rev+"-"+name+".npz")
    if not rpt["serve"]:
        r=serving(task,data,engine,model_path,name,n,world if closed else None,n-cut)
        if not r["build"]["constant_lif"]:raise ArithmeticError("specialization missing")
        rpt["serve"].append(r)
        emit("answer",task,r["verified"],r["host"],r["layout"])
        save(path,rpt)
    if public:
        # Consume one public warm-start pass and compare the validation cost
        # with the already recorded first pass of the actual paired trial.
        ex=Expert.load(root/(task+"-"+TRAIN+"-direct.npz"),engine)
        x,y=data["x"],data["y"]
        fine=ex.finetune(x[:n],y[:n],seed=old["seed"],mask=data["mask"][:n],fit_count=cut,
                         structures=("direct",),passes=1)
        observed=fine.evidence[1]["val_loss"]
        expected=next(r for r in old["rows"] if r["method"]=="warm_direct")["curve"][0]["val_loss"]
        # tasks3 reports 1-correct/n, whereas fit_contacts uses errors/n.
        # Compare their discrete error counts on exactly the same decisions.
        if data["family"]!="end_class":raise ValueError("use terminal classification for this check")
        if round(observed*(n-cut))!=round(expected*(n-cut)):
            raise ArithmeticError(("warm start",observed,expected))
        a=fine.predict(x[n:n+1]);b=fine.prepare().predict(x[n:n+1])
        rpt["public_fit"]=dict(validation=observed,complement_loss=expected,matched=True,decisions=n-cut,errors=round(observed*(n-cut)),selected=fine.name,
                                max_delta=float(abs(a-b).max()))
        emit("public",rpt["public_fit"])
    rpt.update(status="complete",elapsed_s=timed()-begin)
    save(path,rpt);emit("done",task,name,rpt["elapsed_s"])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(*sys.argv[1:4],float(sys.argv[4]),"--public" in sys.argv)
