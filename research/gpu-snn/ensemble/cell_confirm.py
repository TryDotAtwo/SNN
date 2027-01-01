# SPDX-License-Identifier: Apache-2.0
"""Independent paired timings on unseen requests. Never change a frozen choice."""
from pathlib import Path
from types import SimpleNamespace
import json,time,sys,math
import numpy as np
from threadpoolctl import threadpool_limits
from run3 import world_for,save
from engine3 import Engine
from contacts3 import Expert
from cell_panel import Dataset,NATIVE,ranked
from cells import REFERENCE
from cell_speed import bind
from native_events import EventMatrix
from peer_run import check_time
import tasks3

def select(d):
    rows=[r for r in d["rows"] if r["status"]=="work_complete"]
    sel={k:d["selection"][k] for k in ("single_both","batch_both")}
    def allowed(r):
        return all(max(u["orders"])<=1 for u in d["paths"][r["path"]]["records"])
    sel["training"]=ranked([r for r in rows if r["path"]==REFERENCE.path])["name"]
    sel["joint"]=ranked([r for r in rows if allowed(r)])["name"]
    return sel

def endpoint(name,d):
    # No fitting, development features or labels are used for timing.
    seed=d["seed"]
    obj=Dataset.__new__(Dataset)
    obj.native=name in NATIVE;obj.name=name;obj.seed=seed;obj.world=None
    obj.q=SimpleNamespace(batch=d["plan"]["batch"])
    if obj.native:
        obj.test=EventMatrix(name,"test",seed)
        def read(i,j):return obj.test[i:j].get()
        count=len(obj.test)
    else:
        obj.d,_=tasks3.load(name,seed)
        obj.n=obj.d["ntrain"];obj.world=world_for(name,obj.d)
        def read(i,j):return obj.d["x"][obj.n+i:obj.n+j]
        count=len(obj.d["x"])-obj.n
    if count!=d["test_n"]:raise ValueError("changed request count")
    def batch(i,n):
        x=read(i,min(i+n,count))
        if len(x)<n:x=np.pad(x,((0,n-len(x)),(0,0),(0,0)))
        if obj.world:x=x.copy();x[:,1:]=0.
        return np.ascontiguousarray(x,dtype=np.float32)
    return obj,batch

def compare(b,c,batch,n,total,finish,answers=None):
    last={}
    # Alternating orders within each real request remove the need to
    # match different inputs by length or sparsity. Only aggregates leave.
    def one(s,x):
        t=time.perf_counter_ns();out=s.predict(x)
        elapsed=time.perf_counter_ns()-t
        if answers is not None:last[s]=out
        return elapsed
    def pair(x,forward):
        if forward:aa=one(b,x);bb=one(c,x)
        else:bb=one(c,x);aa=one(b,x)
        return aa,bb
    a=batch(0,n)
    b.predict(a);c.predict(a)
    times=[]
    for j,i in enumerate(range(0,total,n)):
        check_time(finish)
        a=batch(i,n)
        if j%2:
            second=pair(a,False);first=pair(a,True)
        else:
            first=pair(a,True);second=pair(a,False)
        times.append([first,second])
        if answers is not None:
            for k,s in enumerate((b,c)):
                part=answers[k,i:i+n]
                part[:]=last[s][:len(part),-1].argmax(-1)
    z=np.asarray(times,float)
    ratio=z[:,:,1]/z[:,:,0]
    return dict(n=n,requests=len(times),tail=total%n,order_ratio=np.median(ratio,axis=0).tolist(),
        ratio=float(np.median(ratio)),base_us=float(np.median(z[:,:,0])/1000.),
        us=float(np.median(z[:,:,1])/1000.),pair_wins=int(np.sum(ratio<=1)),
        same_kernel=b.kernel.profile["key"]==c.kernel.profile["key"],
        kind=[b.kind,c.kind],observed_both=bool(np.all(np.median(ratio,axis=0)<=1)))

def run(name,origin,revision,root,finish):
    root=Path(root)
    key="cells_"+name+"-"+origin
    folder=root/("private-"+key)
    d=json.loads((root/(key+".json")).read_text())
    if (d["task"],d["revision"],d["status"])!=("cells_"+name,origin,"complete"):raise ValueError("parent")
    task="confirm_"+name;dest=root/(task+"-"+revision+".json")
    if dest.exists() and json.loads(dest.read_text())["status"]=="complete":return
    now=time.perf_counter();finish=float(finish)
    # The only allowed choices, fixed before opening the independent requests.
    picks=select(d)
    rows={r["name"]:r for r in d["rows"]}
    b=REFERENCE.name
    out=dict(task=task,revision=revision,parent=origin,test_n=d["test_n"],picks=picks,
             status="measuring",results={})
    useful=[s for s in dict.fromkeys(picks.values()) if s!=b]
    if useful:
        gpu=Engine(d["seed"],"cell_build",study=True)
        if gpu.profile["gpu"]!=d["device"]["gpu"]:raise ValueError("GPU")
        ds,data=endpoint(name,d)
        def load(k):return Expert.load(folder/(k+".npz"),gpu)
        base=load(b);panels={}
        for s in useful:
            check_time(finish)
            r=rows[s];model=load(s)
            item=dict(path=r["path"],val_loss=r["val_loss"],test_loss=r["test_loss"],timing={})
            if "served_loss" in r:item.update(served_loss=r["served_loss"],reused=True)
            else:
                result=ds.evaluate(model,None,True,r.get("beta"),native_service=True)
                item.update(served_loss=result["loss"],reused=False)
            predictions={}
            for label,idx in [("one",0),("batch",-1)]:
                if label=="one" and s not in (picks["single_both"],picks["training"],picks["joint"]):continue
                if label=="batch" and s not in (picks["batch_both"],picks["training"],picks["joint"]):continue
                record=d["paths"][r["path"]]["records"][idx]
                n=record["batch"];count=math.ceil(d["test_n"]/n)
                if n not in panels:panels[n]=bind(base,n,ds.world,count)[0]
                c,_=bind(model,n,ds.world,count)
                pred=None
                if ds.native:pred=predictions[label]=np.empty((2,d["test_n"]),np.int32)
                a=compare(panels[n],c,data,n,d["test_n"],finish,pred)
                if pred is not None:
                    a["correct"]=(pred==ds.test.y).sum(1).tolist()
                    if label=="batch" and "one" in predictions:
                        item["shape_changed"]=(pred!=predictions["one"]).sum(1).tolist()
                a.update(original_ratio=record["median_ratio"],original_orders=record["orders"])
                if r["path"]==REFERENCE.path and not a["same_kernel"]:raise ValueError("different baseline binary")
                item["timing"][label]=a
            out["results"][s]=item
            print("held",name,s,round(item["served_loss"],6),[(k,round(v["ratio"],5),v["observed_both"]) for k,v in item["timing"].items()],flush=True)
    out.update(status="complete",elapsed_s=time.perf_counter()-now)
    save(dest,out)
    print("confirmation",name,len(useful),round(out["elapsed_s"],2),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):run(*sys.argv[1:])
