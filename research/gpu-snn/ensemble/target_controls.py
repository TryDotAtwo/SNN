# SPDX-License-Identifier: Apache-2.0
"""Distinguish global smoothing, confidence and information about rival classes."""
from pathlib import Path
import sys,json,copy
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from engine3 import Engine
from train3 import timed,optimize
from contacts3 import Expert
from cells import REFERENCE,CellExpert,CellModel
from cell_panel import Dataset,check_time
from lif_student import TEACHER
from run3 import emit,save

def controls(soft,labels,seed):
    # All statistics use fitting rows only. Neither class priors nor calibration
    # are estimated on any held-out part. The pairing never crosses classes.
    n,one,k=labels.shape
    if one!=1 or k<2 or labels.shape!=soft.shape:raise ValueError("sequence classification required")
    p=(soft*labels).sum(-1,keepdims=True)
    wrong=(1-labels)/(k-1)
    def smooth(z):return labels*z+wrong*(1-z)
    yield "global",smooth(p.mean())
    yield "confidence",smooth(p)
    rng=np.random.default_rng(seed)
    ix=np.arange(n);y=cp.asnumpy(labels[:,0].argmax(-1))
    averaged=cp.empty_like(soft)
    for c in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==c))
        if len(ids)<2:raise ValueError("cannot move singletons")
        ix[ids]=np.roll(ids,1)
        j=cp.asarray(ids);averaged[j]=soft[j].mean(0)
    if np.any(ix==np.arange(n)) or not np.array_equal(y,y[ix]):raise RuntimeError("derangement")
    yield "class_mean",averaged
    yield "permuted",soft[cp.asarray(ix)]

def main(name,rev,parent,student,folder,finish):
    root=Path(folder);finish=float(finish)
    def read(tag,source):
        v=json.loads((root/(tag+"_"+name+"-"+source+".json")).read_text())
        if v["status"]!="complete" or v["revision"]!=source:raise ValueError("parent")
        return v
    base=read("cells",parent);prev=read("student",student)
    if prev["parent"]!=parent or prev["teacher"]!=TEACHER:raise ValueError("incompatible student")
    key="targets_"+name+"-"+rev
    dest=root/(key+".json");private=root/("private-"+key);private.mkdir(mode=0o700,exist_ok=True)
    seed=base["seed"];path=root/("private-cells_"+name+"-"+parent)
    if dest.exists():
        rep=json.loads(dest.read_text())
        if rep["parent"]!=parent or rep["student"]!=student:raise ValueError("source changed")
        if rep["status"]=="complete":return
    else:
        rep=dict(task="targets_"+name,revision=rev,status="training",seed=seed,parent=parent,
                 student=student,teacher=TEACHER,rows={},elapsed_s=0.)
    t0=timed();offset=rep["elapsed_s"]
    def record():
        rep["elapsed_s"]=timed()-t0+offset;save(dest,rep)
    g=Engine(seed,"cell_build",study=True)
    ds=Dataset(name,seed,Engine(seed,"warp_build"),g);p=ds.q
    if p.description()!=prev["plan"] or g.profile["gpu"]!=prev["gpu"]:raise ValueError("changed source")
    rep.update(plan=p.description(),gpu=prev["gpu"])
    t=timed()
    model=Expert.load(path/(TEACHER+".npz"),g)
    targets=[]
    for i in range(0,p.fit,p.batch):
        y=cp.asarray(model.predict(ds.dev[i:min(p.fit,i+p.batch)]))
        a=cp.exp(y-y.max(-1,keepdims=True));targets.append(a/a.sum(-1,keepdims=True))
    z=cp.concatenate(targets)
    rep.update(preparation_s=timed()-t,mean_p_true=float((p.y*z).sum(-1).mean()))
    for label,target in controls(z,p.y,seed):
        if label in rep["rows"]:continue
        check_time(finish)
        if not bool(cp.isfinite(target).all()) or not cp.allclose(target.sum(-1),1.):raise ArithmeticError(label)
        q=copy.copy(p);q.y=target
        m=CellModel(q,REFERENCE,Expert.load(path/(REFERENCE.name+".npz"),g))
        r,_,w,_=optimize(q,2,lambda a,b:ds.evaluate(a,b),model=m)
        if r["status"]!="work_complete":raise RuntimeError("incomplete")
        ex=CellExpert(q,w,REFERENCE);ex.save(private/(label+".npz"))
        rep["rows"][label]={k:r[k] for k in ("train_s","search_s","val_loss","curve","best_step")}
        emit("train",label,round(1-r["val_loss"],5),round(r["train_s"],3));record()
    for label in ("labels","teacher"):
        old=prev["rows"]["continue_"+label]
        rep["rows"][label]={k:old[k] for k in ("train_s","val_loss","curve","best_step","served_loss")}
    rep["selected"]=min(rep["rows"],key=lambda a:(rep["rows"][a]["val_loss"],rep["rows"][a]["train_s"],a))
    rep["status"]="frozen";record()
    rep["test_n"]=ds.unlock()
    if rep["test_n"]!=prev["test_n"]:raise ValueError("test changed")
    for label,r in rep["rows"].items():
        if "served_loss" not in r:
            check_time(finish)
            m=Expert.load(private/(label+".npz"),g)
            if m.plan!=REFERENCE:raise ValueError("kernel changed")
            r["served_loss"]=ds.evaluate(m,None,True,native_service=True)["loss"];record()
        emit(label,round(1-r["val_loss"],6),round(1-r["served_loss"],6))
    rep["status"]="complete";record()
    emit("done",name,rep["selected"],round(rep["elapsed_s"],1))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
