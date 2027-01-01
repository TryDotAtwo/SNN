# SPDX-License-Identifier: Apache-2.0
"""Compare frozen SHD recipes on the other training speakers without opening test."""
import copy,math,json,sys,time,itertools,gc
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from run3 import save,emit
from engine3 import Engine
from cells import CellModel,Plan,REFERENCE,PRIOR,study_problem
from peer_run import native_test,check_time,timed
from peers import EventProblem,Peer
from native_events import EventMatrix
from ingress import Compressed

def add(d,answers):
    for name,ok in answers.items():
        r=d["models"].setdefault(name,dict(correct=0,group_sum=0.))
        r["correct"]+=int(ok.sum())
        r["group_sum"]+=float(ok.mean())
    for i,j in itertools.combinations(answers,2):
        a,b=answers[i],answers[j]
        key=i+" vs "+j
        v=d["paired"].setdefault(key,dict(win=0,tie=0,loss=0,only_a=0,only_b=0))
        v["win" if a.sum()>b.sum() else "loss" if a.sum()<b.sum() else "tie"]+=1
        v["only_a"]+=int((a&~b).sum());v["only_b"]+=int((~a&b).sum())

def main(part,parts,revision,folder,finish,selected):
    if not 0<=part<parts or not selected:raise ValueError("partitions and policies")
    seed=42;start=timed()
    src=EventMatrix("shd","train",seed,rotate_train=True)
    offsets=list(range(1+part,src.meta["train_groups"],parts))
    if len(offsets)<2:raise ValueError("must aggregate multiple groups")
    specs=list(dict.fromkeys([REFERENCE.name,PRIOR.name]+[Plan.read(t).name for t in selected]))
    names=specs+["adLIF","projected"]
    task="transfer_"+str(part)
    dest=Path(folder)/(task+"-"+revision+".json")
    if dest.exists():
        d=json.loads(dest.read_text())
        if d["parts"]!=parts or d["names"]!=names:raise ValueError("incompatible resume")
        if d["status"]=="complete":return
        prior=d["elapsed_s"]
    else:
        d=dict(task=task,parts=parts,part=part,planned=len(offsets),groups=0,n=0,
            revision=revision,seed=seed,status="training",names=names,
            passes=18,models={},paired={},train_s={})
        prior=0.
    base=Engine(seed,"warp_build")
    g=Engine(seed,"cell_build",study=True)
    d["gpu"]=g.profile["gpu"]
    for index in offsets[d["groups"]:]:
        check_time(finish);src.rotate(index)
        p=EventProblem(base,src,seed)
        p.passes=d["passes"];p.updates=p.passes*p.batches
        p.centre_readout()
        q=study_problem(p,g)
        answer={}
        for name in names:
            check_time(finish)
            if name in specs:m=CellModel(q,name)
            else:
                m=Peer(p,"adLIF") if name=="adLIF" else Compressed(p,"adLIF","tanh",p.encoder)
                m.centre_readout()
            t=timed()
            for batch in p.panels():loss=m.step(batch)
            d["train_s"][name]=d["train_s"].get(name,0.)+timed()-t
            if not math.isfinite(float(loss)):raise ArithmeticError("nonfinite "+name)
            w=m.copy_weights()
            _,answer[name]=native_test(m,w,"factor",src,p.fit,p.batch,seed)
            del m,w
        d["n"]+=len(src)-p.fit;d["groups"]+=1
        add(d,answer)
        d["elapsed_s"]=prior+timed()-start
        if d["groups"]>=2:save(dest,d)
        emit("progress",task,d["groups"],len(offsets),round(d["elapsed_s"],1))
        del answer,p,q
        gc.collect()
    d["status"]="complete"
    save(dest,d)
    emit("complete",task,d["n"],d["models"])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],float(sys.argv[5]),sys.argv[6:])
