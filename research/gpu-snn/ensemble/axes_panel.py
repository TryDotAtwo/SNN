# SPDX-License-Identifier: Apache-2.0
"""A fit-only 3 x 3 design. Reuse the original LIF reference and the deployed graph."""
import sys,json,time,math
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from cells import CellModel,CellExpert,REFERENCE
from engine3 import Engine
from cell_panel import Dataset,check_time
from contacts3 import Expert
from cell_speed import bind
from run3 import emit,save
from train3 import optimize,timed
from coordinates import input_axes,configure

def main(t,rev,parent,root,finish):
    root=Path(root);finish=float(finish)
    tag="axes_"+t;key=tag+"-"+rev
    dest=root/(key+".json")
    private=root/("private-"+key);private.mkdir(mode=0o700,exist_ok=True)
    source="cells_"+t+"-"+parent
    base=json.loads((root/(source+".json")).read_text())
    if base["revision"]!=parent or base["status"]!="complete":raise ValueError("frame source")
    if dest.exists():
        rep=json.loads(dest.read_text())
        if rep["status"]=="complete":return
        if rep["parent"]!=parent:raise ValueError("changed source")
    else:rep=dict(revision=rev,parent=parent,status="training",task=tag,elapsed_s=0.,rows={})
    start=timed();prior=rep["elapsed_s"]
    def record():
        rep["elapsed_s"]=prior+timed()-start
        save(dest,rep)
    seed=base["seed"]
    g=Engine(seed,"cell_build",study=True)
    ds=Dataset(t,seed,Engine(seed,"warp_build"),g)
    p=ds.q
    if p.description()!=base["plan"] or g.profile["gpu"]!=base["device"]["gpu"]:
        raise ValueError("changed comparison")
    rep.update(gpu=g.profile["gpu"],plan=p.description())
    axes,rep["fit_axes"]=input_axes(p)
    emit("axes",rep["fit_axes"])
    original=next(r for r in base["rows"] if r["name"]==REFERENCE.name)
    for basis,mat in axes.items():
        for leak in ("original","mean","distributed"):
            name=basis+"_"+leak
            if name in rep["rows"]:continue
            check_time(finish)
            if name=="native_original":
                rep["rows"][name]=dict(val_loss=original["val_loss"],best_step=original["best_step"],
                    train_s=original["train_s"],reused=True)
            else:
                m=CellModel(p,REFERENCE)
                configure(m,mat,leak)
                a,_,w,_=optimize(p,2,lambda q,x:ds.evaluate(q,x),model=m)
                if a["status"]!="work_complete":raise ArithmeticError("fit")
                expert=CellExpert(p,w,REFERENCE)
                expert.save(private/(name+".npz"))
                rep["rows"][name]=dict(val_loss=a["val_loss"],best_step=a["best_step"],
                    train_s=a["train_s"],curve=a["curve"],changed=a["changed"],reused=False)
            record()
            emit(name,round(1-rep["rows"][name]["val_loss"],6))
    def rank(item):
        name,a=item
        charge=0. if name.startswith("native_") else rep["fit_axes"]["elapsed_s"]
        return a["val_loss"],a["train_s"]+charge,name
    rep["selected"]=min(rep["rows"].items(),key=rank)[0]
    rep["status"]="frozen";record()
    rep["test_n"]=ds.unlock()
    initial=Expert.load(root/("private-"+source)/(REFERENCE.name+".npz"),g)
    reference,_=bind(initial,p.batch,None,1)
    binary=reference.kernel.profile["key"]
    rep["binary"]=binary
    for name,r in rep["rows"].items():
        if "served_loss" in r:continue
        if r["reused"]:r["served_loss"]=original["served_loss"]
        else:
            m=Expert.load(private/(name+".npz"),g)
            b,_=bind(m,p.batch,None,1)
            if b.kernel.profile["key"]!=binary:raise ValueError("different executable")
            r["served_loss"]=ds.evaluate(m,None,True,native_service=True)["loss"]
        emit("check",name,round(1-r["served_loss"],6))
        record()
    rep.update(status="complete")
    record()
    emit("complete",tag,rep["selected"],round(rep["elapsed_s"],1))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
