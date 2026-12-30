# SPDX-License-Identifier: Apache-2.0
"""Blocked speaker transfer. Aggregate only, using SHD training data only."""
import copy,math,sys,gc,time,json,tempfile
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import cupy as cp
from engine3 import Engine
from peers import Peer,EventProblem
from contacts3 import ContactModel,Expert
from currents import Current,Fitted
from native_events import EventMatrix
from peer_run import native_test,save,emit,check_time,timed
from ingress import Compressed

PARENT="4be5e80111a540c3caef254bd0e24ddbc3716177"
# Frozen on the original development speaker. Original batch schedule 57 steps/epoch.
PHASES=dict(plain=18,spike=16,both=16,adLIF=18,projected=4)
PAIRS=(("both","plain"),("both","spike"),("adLIF","both"),("projected","both"),("projected","adLIF"))

def candidate(p,adapt,name):
    if name=="plain":return ContactModel(p,"factor",2)
    if name in ("spike","both"):
        q=copy.copy(p)
        q.gpu=adapt
        adapt.configure(p.batch,p.t,p.end)
        return Current(q,"factor",name)
    if name=="projected":m=Compressed(p,"adLIF","tanh",p.encoder)
    else:m=Peer(p,name)
    m.centre_readout()
    return m

def restore(m,w,p,x):
    current=Fitted(m.p,w,"current_factor")
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"fit.npz"
        current.save(path)
        size=path.stat().st_size
        loaded=Expert.load(path,p.gpu)
    if not bool(cp.array_equal(loaded.adapt,current.adapt)):raise ValueError("current changed")
    original=m.predict(x,w)
    service=loaded.prepare(len(x))
    measured=service.predict(x)
    if not np.array_equal(original.argmax(-1),measured.argmax(-1)):
        raise ValueError("changed decision")
    return dict(path=service.path,kinetics_equal=True,checkpoint_bytes=size,
                decisions=len(x),max_abs=float(np.max(np.abs(measured-original))))

def accumulate(rollup,answers):
    for name,ok in answers.items():
        target=rollup.setdefault(name,dict(correct=0,mean_sum=0.))
        target["correct"]+=int(ok.sum())
        target["mean_sum"]+=float(ok.mean())
    for a,b in PAIRS:
        u,v=answers[a],answers[b]
        rec=rollup.setdefault(a+"_vs_"+b,dict(win=0,tie=0,loss=0,unique_a=0,unique_b=0))
        rec["win" if u.sum()>v.sum() else "loss" if u.sum()<v.sum() else "tie"]+=1
        rec["unique_a"]+=int((u&~v).sum())
        rec["unique_b"]+=int((v&~u).sum())

def run(part,parts,revision,folder,finish):
    if part<0 or part>=parts:raise ValueError("partition")
    root=Path(folder);start=timed();seed=42
    src=EventMatrix("shd","train",seed,rotate_train=True)
    rotations=range(part+1,src.meta["train_groups"],parts)
    if len(rotations)<2:raise ValueError("aggregate at least two groups")
    base=Engine(seed,"warp_build")
    adapt=Engine(seed,"adaptive_build",adaptive=True)
    task="held_groups_"+str(part)
    destination=root/(task+"-"+revision+".json")
    if destination.exists():
        d=json.loads(destination.read_text())
        if (d["revision"],d["parts"],d["part"])!=(revision,parts,part):raise ValueError("source changed")
        if d["status"]=="complete":return
        d["prior_s"]=d["elapsed_s"]
    else:
        d=dict(task=task,revision=revision,parent=PARENT,status="training",parts=parts,part=part,
                groups=0,n=0,planned=len(rotations),device=base.profile["gpu"],seed=seed,
                selected_epochs=PHASES,last_epoch=max(PHASES.values()),fixed={},equal={},train_s={})
    for offset in list(rotations)[d["groups"]:]:
        check_time(finish)
        src.rotate(offset)
        p=EventProblem(base,src,seed)
        p.passes=max(PHASES.values());p.updates=p.passes*p.batches
        p.centre_readout()
        fixed={};equal={};elapsed={}
        for name,when in PHASES.items():
            check_time(finish)
            m=candidate(p,adapt,name)
            stamp=timed();duration=0.
            for step,ids in enumerate(p.panels(),1):
                loss=m.step(ids)
                if step!=when*p.batches and step!=p.updates:continue
                duration+=timed()-stamp
                if not math.isfinite(float(loss)):raise ArithmeticError("nonfinite "+name)
                w=m.copy_weights()
                tag="factor" if name in ("plain","spike","both") else "adLIF"
                _,ok=native_test(m,w,tag,src,src.cut,p.batch,seed)
                if step==when*p.batches:fixed[name]=ok
                if step==p.updates:
                    equal[name]=ok
                    if name=="both" and "restore" not in d and part==0:
                        d["restore"]=restore(m,w,p,src[src.cut:src.cut+p.batch])
                stamp=timed()
            elapsed[name]=duration
            del m,w
        accumulate(d["fixed"],fixed);accumulate(d["equal"],equal)
        d["groups"]+=1;d["n"]+=len(src)-src.cut
        for k,v in elapsed.items():d["train_s"][k]=d["train_s"].get(k,0.)+v
        d["elapsed_s"]=timed()-start+d.get("prior_s",0.)
        # Never serialize group codes, record-level answers or single-group outcomes.
        if d["groups"]>=2:save(destination,d)
        emit("groups",d["groups"],d["planned"],round(d["elapsed_s"],1))
        del p,fixed,equal
        gc.collect()
    d["status"]="complete"
    save(destination,d)
    emit("done",d["groups"],d["n"],d["fixed"],d["equal"])

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],float(sys.argv[5]))
