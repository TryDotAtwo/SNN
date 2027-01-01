# SPDX-License-Identifier: Apache-2.0
"""Controlled return to the original, one-state hard-reset inference kernel."""
from pathlib import Path
import sys,copy,time,json,math
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from train3 import timed,optimize
from engine3 import Engine
from contacts3 import Expert
from cells import CellModel,CellExpert,REFERENCE,PRIOR
from cell_panel import Dataset,Predictor,check_time
from cell_speed import bind
from cell_confirm import compare
from run3 import emit,save
from lif_projection import to_lif

TEACHER="softpre-1-box-direct"
OTHER="softpre-0-box-factor"

def main(name,rev,parent,folder,finish):
    root=Path(folder);finish=float(finish)
    src="cells_"+name+"-"+parent
    original=json.loads((root/(src+".json")).read_text())
    if original["status"]!="complete" or original["revision"]!=parent:raise ValueError("parent")
    task="student_"+name;key=task+"-"+rev
    dest=root/(key+".json");private=root/("private-"+key);private.mkdir(mode=0o700,exist_ok=True)
    seed=original["seed"]
    if dest.exists():
        rep=json.loads(dest.read_text())
        if rep["status"]=="complete":return
        if rep["parent"]!=parent:raise ValueError("source")
    else:
        rep=dict(task=task,revision=rev,status="training",parent=parent,seed=seed,
                 starts={},rows={},elapsed_s=0.,teacher=TEACHER)
    previous=rep["elapsed_s"];begin=timed()
    def record():
        rep["elapsed_s"]=previous+timed()-begin
        save(dest,rep)
    g=Engine(seed,"cell_build",study=True)
    ds=Dataset(name,seed,Engine(seed,"warp_build"),g)
    p=ds.q
    if p.description()!=original["plan"] or g.profile["gpu"]!=original["device"]["gpu"]:
        raise ValueError("changed source")
    rep.update(plan=p.description(),gpu=g.profile["gpu"])
    def old(label):return Expert.load(root/("private-"+src)/(label+".npz"),g)
    def new(label):return Expert.load(private/(label+".npz"),g)
    source={r["name"]:r for r in original["rows"]}
    initials=[("continue",REFERENCE.name,False)]+[(kind+"_"+tag,label,kind=="project")
        for tag,label in [("pre",PRIOR.name),("soft",OTHER),("full",TEACHER)] for kind in ("copy","project")]
    for tag,label,project in initials:
        if tag in rep["starts"]:continue
        check_time(finish);s=timed()
        model=old(label)
        if tag=="continue":m=model;proof={}
        else:m,proof=to_lif(model,p.x if project else None,batch=p.batch,normalized=True)
        elapsed=timed()-s
        v=source[label]["val_loss"] if tag=="continue" else ds.evaluate(Predictor(m),None)["loss"]
        m.save(private/(tag+".npz"))
        rep["starts"][tag]=dict(source=label,calibration=proof,copy_s=elapsed,val_loss=v,
                   source_fit_s=source[label]["train_s"],source_best_step=source[label]["best_step"])
        emit("start",tag,round(v,5),round(elapsed,3));record()

    mentor=old(TEACHER)
    s=timed();targets=[]
    for i in range(0,p.fit,p.batch):
        x=ds.dev[i:min(i+p.batch,p.fit)]
        y=cp.asarray(mentor.predict(x))
        w=cp.exp(y-y.max(-1,keepdims=True))
        targets.append(w/w.sum(-1,keepdims=True))
    soft=cp.concatenate(targets)
    if soft.shape!=p.y.shape or not bool(cp.isfinite(soft).all()):raise ValueError("teacher")
    rep.update(distill_s=timed()-s,teacher_fit_confidence=float(soft.max(-1).mean()))
    for tag,_,_ in initials:
        for method in ("labels","teacher"):
            alias=tag+"_"+method
            if alias in rep["rows"]:continue
            check_time(finish)
            q=copy.copy(p)
            if method=="teacher":q.y=soft
            m=CellModel(q,REFERENCE,new(tag))
            row,_,w,_=optimize(q,2,lambda a,b:ds.evaluate(a,b),model=m)
            if row["status"]!="work_complete":raise ValueError("incomplete transfer")
            deployed=CellExpert(q,w,REFERENCE)
            deployed.save(private/(alias+".npz"))
            rep["rows"][alias]=dict(start=tag,target=method,val_loss=row["val_loss"],
                 best_step=row["best_step"],train_s=row["train_s"],fit_s=row["search_s"],
                 curve=row["curve"],changed=row["changed"])
            emit("student",alias,round(row["val_loss"],6),round(row["train_s"],3));record()
    allrows={**rep["starts"],**rep["rows"]}
    def cost(name):
        a=allrows[name];tag=a.get("start",name);b=rep["starts"][tag]
        fee=b["source_fit_s"]+b["copy_s"]+a.get("fit_s",0.)
        if a.get("target")=="teacher":
            fee+=rep["distill_s"]
            if b["source"]!=TEACHER:fee+=source[TEACHER]["train_s"]
        return fee
    for k,v in allrows.items():v["standalone_fit_s"]=cost(k)
    def rank(k):return (allrows[k]["val_loss"],cost(k),k)
    rep["selected"]=min(allrows,key=rank)
    rep["matched"]=min((k for k in allrows if k.startswith("continue")),key=rank)
    rep["status"]="frozen";record()
    rep["test_n"]=ds.unlock();check_time(finish)
    for label,a in allrows.items():
        if "served_loss" in a:continue
        if label=="continue":
            a["served_loss"]=source[REFERENCE.name]["served_loss"]
        else:
            a["served_loss"]=ds.evaluate(new(label),None,True,native_service=True)["loss"]
        record()
    # The winning student and original teacher have different kernels.
    # Compare each to the original one-state LIF on every held request.
    panels={}
    for label,m in [("teacher",mentor),("student",new(rep["selected"]))]:
        panels[label]={}
        if label=="student" and rep["selected"]=="continue":continue
        for endpoint,b in [("one",1),("batch",p.batch)]:
            count=math.ceil(rep["test_n"]/b)
            base,_=bind(old(REFERENCE.name),b,None,count);candidate,_=bind(m,b,None,count)
            def get(i,n):
                x=ds.test[i:min(i+n,len(ds.test))].get()
                return np.pad(x,((0,n-len(x)),(0,0),(0,0))) if len(x)<n else x
            z=compare(base,candidate,get,b,rep["test_n"],finish)
            if label=="student" and not z["same_kernel"]:raise ValueError("inference changed")
            panels[label][endpoint]=z
            del base,candidate
    rep.update(timing=panels,status="complete")
    record()
    for k,r in allrows.items():emit(k,round(1-r["val_loss"],5),round(1-r["served_loss"],5))
    emit("complete",task,rep["selected"],rep["matched"],round(rep["elapsed_s"],1))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
