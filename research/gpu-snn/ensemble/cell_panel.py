# SPDX-License-Identifier: Apache-2.0
"""One task, every crossed cell policy, no Python tick loop. Aggregate exports only."""
import copy,math,gc,json,shutil,sys,time,os
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from engine3 import Engine,N,F
from run3 import world_for,save,emit,TASKS
from train3 import Problem,timed,optimize,state_changes
from contacts3 import Expert
from cells import CellExpert,CellModel,Plan,PLANS,REFERENCE,PRIOR,study_problem
from cell_speed import Compare
from peer_run import check_time,native_test
from native_events import EventMatrix
from peers import EventProblem,Peer
from ingress import Compressed
import tasks3

NATIVE=("nmnist","shd","ssc")
def ranked(rows):
    return min(rows,key=lambda r:(r["val_loss"],r["inference_parameters"],r["train_s"],r["name"]))

class Dataset:
    def __init__(self,name,seed,base,engine):
        self.name=name;self.seed=seed;self.base=base;self.world=None
        self.native=name in NATIVE
        if self.native:
            self.dev=x=EventMatrix(name,"train",seed)
            self.cut=x.cut;self.n=len(x);self.meta=x.meta
            p=EventProblem(base,x,seed)
        else:
            self.d,cut=tasks3.load(name,seed)
            d=self.d
            self.n=d["ntrain"];self.cut=cut;self.meta=d["meta"]
            p=Problem(base,d["x"],d["y"],d["mask"],cut,seed,d["family"],increment=name=="forecast")
            self.world=world_for(name,d)
        p.centre_readout()
        self.original=p
        self.q=study_problem(p,engine)
        self.nval=self.n-self.cut
        self.sample=self.get(self.cut,min(self.n,self.cut+p.batch))
        self.test=None
    def get(self,i,j):
        if self.native:return self.dev[i:j].get()
        return self.d["x"][i:j]
    def unlock(self):
        if self.native:self.test=EventMatrix(self.name,"test",self.seed)
        return len(self.test) if self.native else len(self.d["x"])-self.n
    def evaluate(self,m,w,test=False,beta=None,*,native_service=False):
        p=self.q;live=self.world
        if self.native and not native_service:
            src,offset=(self.test,0) if test else (self.dev,self.cut)
            return native_test(m,w,"factor",src,offset,p.batch,self.seed)[0]
        if native_service:
            if not isinstance(m,CellExpert):raise ValueError("needs exported expert")
            # One static graph, including the final partial batch. Rows independent.
            s=m.prepare(p.batch,live if live and live[0]!=3 else None)
            if s.path!="resident":raise RuntimeError("native export failed: "+s.reason)
        if self.native:
            src=self.test if test else self.dev
            begin=0 if test else self.cut
            correct=0
            for i in range(begin,len(src),p.batch):
                a=src[i:i+p.batch]
                b=len(a)
                if b!=p.batch:a=cp.pad(a,((0,p.batch-b),(0,0),(0,0)))
                y=s.predict(a)[:b]
                if not np.isfinite(y).all():raise ArithmeticError("service nonfinite")
                correct+=int(np.sum(y[:,-1].argmax(-1)==src.y[i:i+b]))
            return dict(loss=1.-correct/(len(src)-begin),correct=correct)
        u,v=(self.n,len(self.d["x"])) if test else (self.cut,self.n)
        a=self.d["x"][u:v]
        def sequence(closed):
            answers=[]
            for off in range(0,len(a),p.batch):
                rows=a[off:off+p.batch]
                if native_service and (closed or not live or live[0]==3):
                    b=len(rows)
                    if b<p.batch:rows=np.pad(rows,((0,p.batch-b),(0,0),(0,0)))
                    y=s.predict(rows)[:b]
                elif native_service:y=m.predict(rows)
                else:y=m.predict(rows,w,live if closed else None)
                if not np.isfinite(y).all():raise ArithmeticError("nonfinite endpoint")
                answers.append(y)
            return np.concatenate(answers)
        pred=sequence(False)
        closed=sequence(True) if live and live[0]!=3 else None
        stats,loss,beta=tasks3.evaluate_split(self.name,self.d,u,v,pred,closed,beta)
        if not math.isfinite(loss):raise ArithmeticError("invalid task score")
        return dict(metrics=stats,loss=loss,beta=beta)

class Predictor:
    def __init__(self,expert):self.expert=expert
    def predict(self,x,w=None,world=None):return self.expert.predict(x,world)

def one_fit(ds,spec,folder,finish,*,objective=None):
    check_time(finish);p=ds.q
    t=timed()
    if objective is None:m=CellModel(p,spec)
    else:
        from ctc_loss import SequenceCell
        m=SequenceCell(p,spec,objective)
    def measure(model,w):
        check_time(finish)
        return ds.evaluate(model,w)
    r,_,w,result=optimize(p,2,measure,model=m)
    expert=CellExpert(p,w,spec)
    expert.save(folder/(spec.name+".npz"))
    state=r["changed"]
    if spec.banks:
        state["mixer"]=int((expert.mix!=cp.tile(cp.eye(32,dtype=F),(1,spec.banks))).sum())
    state["membrane"]=int((expert.adapt[1].astype(cp.float16)!=0).sum())
    state["spike"]=int((expert.adapt[2].astype(cp.float16)!=0).sum())
    row=dict(name=spec.name,law=spec.law,method=spec.matrix,slope=spec.slope,banks=spec.banks,
             path=spec.path,status=r["status"],steps=r["steps"],best_step=r["best_step"],
             train_s=r["train_s"],to_best_s=r["best_train_s"],elapsed_s=timed()-t,
             val_loss=r["val_loss"],beta=result.get("beta"),training_curve=r["curve"],
             buffers=r["native_buffers_bytes"],pool_observed=r["pool_live_observed_bytes"],
             changed=state,**spec.parameters(p))
    return row

def freeze(rows,paths):
    valid=[r for r in rows if r.get("status")=="work_complete" and r["path"] in paths
              and "records" in paths[r["path"]]]
    picks=dict(any=ranked(valid)["name"])
    for index,label in [(0,"single"),(-1,"batch")]:
        def timing(r):return paths[r["path"]]["records"][index]
        for target,stat in [(label,lambda r:timing(r)["median_ratio"]),
                            (label+"_both",lambda r:max(timing(r)["orders"]))]:
            x=[r for r in valid if stat(r)<=1.]
            picks[target]=ranked(x)["name"] if x else None
    return picks

def train_peers(ds,folder,finish,record,savepoint):
    # Independent library-compatible controls on previously unobserved SSC.
    # Not part of the neuron/mixing factorial.
    from peer_run import fit
    p=ds.original
    for name in ("adLIF","RadLIF","projected"):
        if name in record:continue
        m=Compressed(p,"adLIF","tanh",p.encoder) if name=="projected" else Peer(p,name)
        m.centre_readout()
        r,w=fit(p,m.kind,m,lambda a,v,_:ds.evaluate(a,v),finish)
        data={"w%d"%i:x.get() for i,x in enumerate(w)}
        np.savez(folder/(name+".npz"),centre=m.centre.get(),**data)
        record[name]=dict(val_loss=r["val_loss"],train_s=r["train_s"],best_step=r["best_step"],
                          params=m.count)
        emit("peer",name,r["val_loss"])
        savepoint()

def test_peers(ds,folder,record):
    p=ds.original
    for name,row in record.items():
        if "test_loss" in row:continue
        m=Compressed(p,"adLIF","tanh",p.encoder) if name=="projected" else Peer(p,name)
        with np.load(folder/(name+".npz"),allow_pickle=False) as a:
            m.centre=cp.asarray(a["centre"])
            w=tuple(cp.asarray(a["w%d"%i]) for i in range(len(a.files)-1))
        stats=ds.evaluate(m,w,True)
        row.update(test_loss=stats["loss"],test=stats["metrics"])

def run(name,revision,folder,finish,transfer=(),parallelize=None):
    if name not in TASKS+list(NATIVE):raise ValueError(name)
    seed=42;root=Path(folder)
    title="cells_"+name;key=title+"-"+revision
    dest=root/(key+".json")
    private=root/("private-"+key);private.mkdir(mode=0o700,exist_ok=True,parents=True)
    prev=json.loads(dest.read_text()) if dest.is_file() else {}
    if prev.get("status")=="complete":return
    check_time(finish)
    begin=timed()
    base=Engine(seed,"warp_build")
    gpu=Engine(seed,"cell_build",study=True)
    ds=Dataset(name,seed,base,gpu);p=ds.q
    if name=="ssc":
        if not transfer:raise ValueError("frozen transfer list required for SSC")
        plans=tuple(dict.fromkeys([REFERENCE,PRIOR]+[Plan.read(x) for x in transfer]))
    else:
        plans=tuple(dict.fromkeys([REFERENCE,PRIOR]+list(PLANS)))
    if prev:
        rep=prev
        if (rep["revision"],rep["task"],rep["plan"],rep["policies"])!=(revision,title,p.description(),[s.name for s in plans]):
            raise ValueError("incompatible recovery")
        prior=rep["elapsed_s"]
    else:
        rep=dict(task=title,revision=revision,status="training",seed=seed,device=gpu.profile,
            source=ds.meta,plan=p.description(),validation_n=ds.nval,rows=[],paths={},controls={},
            setup_s=timed()-begin,policies=[s.name for s in plans])
        prior=0.
    def record():
        rep["elapsed_s"]=prior+timed()-begin
        save(dest,rep)
    emit("ready",name,len(plans),p.batch,p.t,p.updates,gpu.profile["gpu"])
    record()
    if name=="shd" and "gradient_check" not in rep:
        import cell_check
        rep["gradient_check"]=cell_check.check(p,base);emit("reverse checked")
        record()
    if name=="ssc":train_peers(ds,private,finish,rep["controls"],record)
    def load(tag):return Expert.load(private/(tag+".npz"),gpu)
    rows=rep["rows"]
    paths=rep["paths"]
    if parallelize is not None and rep["status"]=="training":
        parallelize(ds,plans,rep,private,finish,record)
    for spec in plans:
        if any(r["name"]==spec.name for r in rows):continue
        start=timed()
        try:
            r=one_fit(ds,spec,private,finish)
        except (ArithmeticError,FloatingPointError,cp.cuda.memory.OutOfMemoryError) as e:
            r=dict(name=spec.name,path=spec.path,status=type(e).__name__,elapsed_s=timed()-start)
            gc.collect();cp.get_default_memory_pool().free_all_blocks()
        rows.append(r)
        emit("fit",name,len(rows),spec.name,r["status"],r.get("val_loss"),round(r["elapsed_s"],3))
        record()
        if r["status"]!="work_complete" and spec==REFERENCE:raise ArithmeticError("baseline failed")
    bypath={}
    for r in rows:
        if r["status"]=="work_complete":bypath.setdefault(r["path"],[]).append(r)
    if not rep.get("selection"):
        rep["status"]="timing";record()
        s=Compare(load(REFERENCE.name),ds.sample,ds.world,ds.nval)
        for key2,subset in bypath.items():
            if key2 in paths and "records" in paths[key2]:continue
            check_time(finish)
            winner=ranked(subset)["name"] if key2!=REFERENCE.path else REFERENCE.name
            row=s.time(load(winner))
            paths[key2]=row
            emit("path",name,key2,winner,[round(q["median_ratio"],4) for q in row["records"]])
            record()
        del s
        rep["selection"]=freeze(rows,paths)
        rep["status"]="frozen";record()
        emit("frozen",name,rep["selection"])
    check_time(finish)
    rep["test_n"]=ds.unlock()
    if ds.native:rep["test_source"]=ds.test.meta
    rep["status"]="evaluation"
    if name=="ssc":test_peers(ds,private,rep["controls"])
    record()
    selected=set(rep["selection"].values())|{REFERENCE.name,PRIOR.name}
    for r in rows:
        if r["status"]!="work_complete" or "test_loss" in r:continue
        check_time(finish)
        m=load(r["name"])
        result=ds.evaluate(Predictor(m),None,True,r.get("beta"))
        if r["name"] in selected:
            deployed=ds.evaluate(m,None,True,r.get("beta"),native_service=True)
            r["served_loss"]=deployed["loss"]
        r.update(test_loss=result["loss"],test=result["metrics"])
        if r["name"] in selected:emit("selected",name,r["name"],r["test_loss"],r.get("served_loss"))
        record()
    rep["status"]="complete";record()
    emit("complete",name,len(rows),len(paths),round(rep["elapsed_s"],1))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(*sys.argv[1:4],float(sys.argv[4]),sys.argv[5:])
