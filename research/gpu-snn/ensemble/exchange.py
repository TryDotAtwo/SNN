# SPDX-License-Identifier: Apache-2.0
"""Swap the learned 32-channel interface in both directions. Development only."""
import time,sys,json
import cupy as cp
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from native_events import EventMatrix
from engine3 import Engine,F
from peers import EventProblem
from contacts3 import ContactModel
from peer_run import fit,native_test,save,emit,check_time,timed,reload_private
from ingress import PARENT,Compressed

TRANSFER="8969e469a8df1aaf09851ef68201b37f7e292cee"

class FixedEncoder(ContactModel):
    # Preserve every core and readout gradient of the ordinary operator,
    # including Adam. Its first two moments on the frozen encoder are unused.
    def lock(self,encoder):
        self.fixed=encoder
        self.params[1][...]=encoder
        return self
    def step(self,ids):
        loss=super().step(ids)
        self.params[1][...]=self.fixed
        return loss

def main(task,rev,folder,finish):
    start=timed()
    root=Path(folder);check_time(finish)
    anchor=json.loads((root/("ingress_"+task+"-"+TRANSFER+".json")).read_text())
    seed=anchor["seed"];core=anchor["warp"];kind=anchor["peer"]
    src=EventMatrix(task,"train",seed)
    p=EventProblem(Engine(seed,"warp_build"),src,seed)
    if p.description()!=anchor["plan"] or src.meta!=anchor["source"]:raise ValueError("source mismatch")
    p.centre_readout()
    def score(m,w,name):return native_test(m,w,name,src,p.fit,p.batch,seed)[0]
    chosen=next(r for r in anchor["rows"] if r["mode"]=="tanh")
    # Recover only the missing teacher checkpoint, never repeat its full search.
    model=Compressed(p,kind,"tanh",p.encoder)
    model.centre_readout()
    it=p.panels()
    for _ in range(chosen["best_step"]):model.step(next(it))
    weights=model.copy_weights()
    val=score(model,weights,kind)["loss"]
    if val!=chosen["val_loss"]:raise ValueError("different teacher on replay")
    enc=weights[-1]
    warped=reload_private(root/("private-"+task+"-"+PARENT)/core,None,core)
    output=dict(task="exchange_"+task,status="training",revision=rev,parent=TRANSFER,
        device=p.gpu.profile["gpu"],seed=seed,source=src.meta,plan=p.description(),
        warp=core,peer=kind,teacher_step=chosen["best_step"],teacher_val_loss=val,
        teacher_search_s=chosen["search_s"],teacher_train_s=chosen["best_train_s"],
        teacher_recovered_s=timed()-start,warp_val_loss=anchor["warp_val_loss"],
        peer_on_warp=next(r["val_loss"] for r in anchor["rows"] if r["mode"]=="warp_frozen"),rows=[])
    del model,weights
    # Test whether removing the adaptive current from the peer costs quality
    # on the same frozen code and with the same number of spiking cells.
    if "ad" in kind:
        plain=kind.replace("ad","")
        control=Compressed(p,kind,"warp_frozen",warped[1])
        control.adapt=False
        from peers import module,symbol
        control.fwd,control.rev=[module().get_function(symbol(op,control.rec,False)) for op in ("unroll","adjoint")]
        control.params[1][1:]=0
        control.count-=3*control.h
        control.centre_readout()
        r,_=fit(p,plain,control,score,finish)
        r.update(mode="plain_on_warp",train_parameters=control.count-control.enc.size)
        output["rows"].append(r)
        emit("plain_on_warp",r["val_loss"])
        del control
    # Same warp weights and same fit-only readout center initialization for
    # all arms; these encoder replacements do not change the deployed graph.
    for mode in ("random_frozen","peer_frozen","peer_joint"):
        check_time(finish)
        if mode=="peer_joint":
            m=ContactModel(p,core,2)
            m.params[1][...]=enc
        else:
            m=FixedEncoder(p,core,2).lock(enc if mode=="peer_frozen" else p.encoder)
        r,w=fit(p,core,m,score,finish)
        if mode!="peer_joint":r["train_parameters"]-=p.encoder.size
        ref=p.encoder if mode=="random_frozen" else enc
        r.update(mode=mode,changed_encoder=int((w[1]!=ref).sum()))
        if mode!="peer_joint" and r["changed_encoder"]:raise ValueError("frozen weights changed")
        output["rows"].append(r)
        emit("exchange",mode,r["val_loss"],r["best_step"],r["train_s"])
        del m,w
    output.update(status="complete",elapsed_s=timed()-start)
    save(root/(output["task"]+"-"+rev+".json"),output)

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:4],float(sys.argv[4]))
