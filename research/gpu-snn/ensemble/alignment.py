# SPDX-License-Identifier: Apache-2.0
"""Post-panel diagnostic. Change the loss only, keep native inference and task scoring."""
from pathlib import Path
import json,sys,time
import numpy as np
from threadpoolctl import threadpool_limits
from run3 import save,emit
from engine3 import Engine
from cell_panel import Dataset,one_fit,freeze,ranked,check_time
from cells import CellModel,Plan,REFERENCE
from contacts3 import Expert
from digit_edits import profile
from ctc_loss import Transcripts,verify

def main(revision,parent,root,finish):
    root=Path(root);finish=float(finish)
    base=json.loads((root/("cells_speech-"+parent+".json")).read_text())
    if base["status"]!="complete" or base["revision"]!=parent:raise ValueError("frame panel")
    dest=root/("alignment-"+revision+".json")
    if dest.exists():
        out=json.loads(dest.read_text())
        if out["status"]=="complete":return
        if out["parent"]!=parent:raise ValueError("different source")
        previous=out["elapsed_s"]
    else:
        out=dict(task="alignment",status="training",revision=revision,parent=parent,objectives={})
        previous=0.
    started=time.monotonic()
    def record():
        out["elapsed_s"]=previous+time.monotonic()-started
        save(dest,out)
    seed=base["seed"]
    gpu=Engine(seed,"cell_build",study=True)
    ds=Dataset("speech",seed,Engine(seed,"warp_build"),gpu)
    if ds.q.description()!=base["plan"] or gpu.profile["gpu"]!=base["device"]["gpu"]:
        raise ValueError("training contract changed")
    data=ds.d
    y=data["y"][:ds.cut];mask=data["mask"][:ds.cut];blank=y.shape[-1]-1
    transcripts=data["private"]["episodes"][:ds.cut]
    order=[Plan.read(x) for x in base["policies"]]
    objectives={};folders={}
    out["gpu"]=gpu.profile["gpu"];out["plan"]=ds.q.description()
    # Compare a minimal-edit degenerate predictor using only fit labels.
    symbols=np.bincount(np.concatenate(transcripts),minlength=blank)
    common=int(symbols.argmax())
    objects=("free","anchored")
    for key in objects:
        obj=objectives[key]=Transcripts(y,mask,blank,key=="anchored")
        label=obj.labels.get();count=obj.shape.get()
        if not all(row[1:k:2].tolist()==expected for row,(_,k),expected in zip(label,count,transcripts)):
            raise ValueError("frame annotations lost a repeated digit")
        folder=folders[key]=root/("private-"+key+"-"+revision)
        folder.mkdir(exist_ok=True,mode=0o700)
        block=out["objectives"].setdefault(key,dict(rows=[]))
        if "check" not in block:
            i=next((j for j,u in enumerate(transcripts) if any(a==b for a,b in zip(u,u[1:]))),0)
            logits=CellModel(ds.q,REFERENCE).predict(data["x"][i:i+1])[0]
            block["check"]=verify(obj,logits,i)
            emit("checked",key,block["check"]);record()
    for spec in order:
        for key in objects:
            block=out["objectives"][key]
            if any(r["name"]==spec.name for r in block["rows"]):continue
            check_time(finish)
            try:r=one_fit(ds,spec,folders[key],finish,objective=objectives[key])
            except ArithmeticError:r=dict(name=spec.name,path=spec.path,status="nonfinite")
            block["rows"].append(r);record()
            emit("fit",key,len(block["rows"]),spec.name,r.get("val_loss"),round(out["elapsed_s"],1))
    for key,block in out["objectives"].items():
        # Use the original measurements of the corresponding inference binaries.
        choices=freeze(block["rows"],base["paths"])
        choices["same"]=ranked([r for r in block["rows"] if r["path"]==REFERENCE.path
                      and r["status"]=="work_complete"])["name"]
        block["choices"]=choices
    out["status"]="frozen";record()
    out["test_n"]=ds.unlock()
    truth=data["private"]["test"]
    n=ds.n
    dummy=np.zeros_like(data["y"][n:]);dummy[:,:,common]=1.
    out["constant"]=profile(truth,data["mask"][n:],dummy)
    for key,block in out["objectives"].items():
        selected=set(block["choices"].values())|{REFERENCE.name,base["selection"]["single_both"],base["selection"]["any"]}
        for row in block["rows"]:
            if row["status"]!="work_complete" or "test" in row:continue
            check_time(finish)
            model=Expert.load(folders[key]/(row["name"]+".npz"),gpu)
            # Return all logits through the native path (same greedy decoder).
            service=model.prepare(out["test_n"])
            if service.path!="resident":raise ValueError("native service")
            pred=service.predict(data["x"][n:])
            if not np.isfinite(pred).all():raise ValueError("nonfinite trajectory")
            native=profile(truth,data["mask"][n:],pred)
            row.update(test=native,test_loss=native["edits"]/native["total_digits"],
                       binary=service.kernel.profile["key"])
            source=base["paths"][row["path"]]["records"][0]
            if row["binary"]!=source["code"]:raise ValueError("changed service binary")
            if row["name"] in selected:emit("selected",key,row["name"],row["test_loss"],native["exact"],native["emitted"])
            record()
    out["status"]="complete";record()
    emit("complete",out["task"],round(out["elapsed_s"],2))
if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
