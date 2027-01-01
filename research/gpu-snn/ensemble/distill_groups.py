# SPDX-License-Identifier: Apache-2.0
"""Group transfer of a time-matched intervention. No test set or target group tuning."""
from pathlib import Path
import copy,gc,json,math,sys
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from run3 import save,emit
from train3 import timed
from engine3 import Engine
from cells import CellModel,CellExpert,REFERENCE,study_problem
from cell_groups import add
from lif_student import TEACHER
from peers import EventProblem
from native_events import EventMatrix
from peer_run import native_test,check_time

def main(part,parts,rev,root,finish):
    part,parts=int(part),int(parts);finish=float(finish)
    src=EventMatrix("shd","train",42,rotate_train=True)
    if not 0<=part<parts:raise ValueError("partition")
    work=list(range(part+1,src.meta["train_groups"],parts))
    if len(work)<2:raise ValueError("group privacy")
    key="distill_"+str(part)
    dest=Path(root)/(key+"-"+rev+".json")
    names=["initial","teacher","labels","soft"]
    if dest.exists():
        row=json.loads(dest.read_text())
        if row["parts"]!=parts or row["names"]!=names:raise ValueError("changed partition")
        if row["status"]=="complete":return
    else:
        row=dict(task=key,status="running",part=part,parts=parts,planned=len(work),groups=0,n=0,
                 revision=rev,models={},paired={},names=names,train_s={k:0. for k in names},
                 passes=18,initial=REFERENCE.name,teacher=TEACHER,target_s=0.,elapsed_s=0.)
    original=Engine(42,"warp_build")
    gpu=Engine(42,"cell_build",study=True)
    row["gpu"]=gpu.profile["gpu"]
    def fit(tag,q,plan,start=None):
        check_time(finish);t=timed()
        m=CellModel(q,plan,start)
        for batch in q.panels():loss=m.step(batch)
        end=timed()
        if not math.isfinite(float(loss)):raise ArithmeticError(tag)
        row["train_s"][tag]+=end-t
        w=m.copy_weights()
        _,ok=native_test(m,w,"factor",src,q.fit,q.batch,42)
        return CellExpert(q,w,plan),ok
    for idx in work[row["groups"]:]:
        begin=timed();src.rotate(idx)
        p=EventProblem(original,src,42)
        p.passes=row["passes"];p.updates=p.passes*p.batches
        p.centre_readout()
        q=study_problem(p,gpu)
        correct={}
        teacher,correct["teacher"]=fit("teacher",q,TEACHER)
        initial,correct["initial"]=fit("initial",q,REFERENCE)
        _,correct["labels"]=fit("labels",q,REFERENCE,initial)
        begin_target=timed();probs=[]
        for i in range(0,p.fit,p.batch):
            x=src[i:min(i+p.batch,p.fit)]
            y=cp.asarray(teacher.predict(x))
            z=cp.exp(y-y.max(-1,keepdims=True))
            probs.append(z/z.sum(-1,keepdims=True))
        student=copy.copy(q);student.y=cp.concatenate(probs)
        row["target_s"]+=timed()-begin_target
        _,correct["soft"]=fit("soft",student,REFERENCE,initial)
        row["n"]+=len(src)-p.fit;row["groups"]+=1
        add(row,{k:correct[k] for k in names})
        row["elapsed_s"]+=timed()-begin
        if row["groups"]>=2:save(dest,row)
        emit("group",row["groups"],len(work),round(row["elapsed_s"],2))
        del student,correct,teacher,initial,p,q,probs
        gc.collect()
    row.update(status="complete");save(dest,row)
    emit("complete",key,row["n"],row["models"])

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
