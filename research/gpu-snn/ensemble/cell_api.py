# SPDX-License-Identifier: Apache-2.0
"""Exercise one full fit, weight-only resume, native export and strict fallback."""
import sys,json
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
from cells import fit,CellExpert,REFERENCE
from contacts3 import Expert
from run3 import save
import tasks3

def run(rev,root):
    seed=42
    d,cut=tasks3.load("image",seed)
    # Only training and validation inputs. The original mixed explicit-plan
    # check is archived separately. Here exercise automatic fit and resume.
    n=d["ntrain"];x=d["x"][:n];y=d["y"][:n]
    cfg=dict(fit_count=cut,mask=d["mask"][:n],seed=seed,passes=1)
    first=fit(x,y,family=d["family"],preserve_kernel=True,**cfg)
    if first.plan!=REFERENCE or len(first.evidence)!=1:raise ValueError("automatic first action")
    probe=x[cut:]
    before=first.predict(probe)
    folder=Path(root)/("private-cell_api-"+rev)
    folder.mkdir(mode=0o700,exist_ok=True)
    path=folder/"initial.npz"
    first.save(path);saved=Expert.load(path,first.p.gpu)
    if (not isinstance(saved,CellExpert) or saved.plan!=first.plan or
            not np.array_equal(before,saved.predict(probe))):raise ValueError("restore")
    nbytes=path.stat().st_size
    # Exercise a nonempty final partial packet if at least three rows exist.
    batch=max(1,len(probe)-1)
    best=saved.finetune(x,y,preserve_kernel=True,service_batch=batch,**cfg)
    best.save(folder/'continued.npz')
    checked=[]
    for candidate,nrows in ((first,1),(best,batch)):
        svc=candidate.prepare(nrows)
        hits=0
        for i in range(0,len(probe),nrows):
            part=probe[i:i+nrows]
            z=svc.predict(np.pad(part,((0,nrows-len(part)),(0,0),(0,0))))[:len(part)]
            hits+=int((z[:,-1].argmax(-1)==y[cut+i:cut+i+len(part),-1].argmax(-1)).sum())
        meta=min((e["service"] for e in candidate.evidence if "service" in e),key=lambda r:r["val_loss"])
        if (meta["batch"]!=nrows or meta["valid"]!=len(probe) or
            meta["calls"]!=(len(probe)+nrows-1)//nrows or
            round(len(probe)*(1-meta["val_loss"]))!=hits):raise ValueError("served selection")
        checked.append(meta)
    strict=best.prepare(len(probe),strict=True)
    resident=best.prepare(len(probe))
    ref=best.predict(probe)
    if not np.array_equal(ref,strict.predict(probe)):raise ValueError("strict path")
    if resident.path!="resident":raise ValueError("resident export: "+resident.reason)
    native=resident.predict(probe)
    if not np.isfinite(native).all():raise ValueError("nonfinite service")
    evidence=best.evidence
    data=dict(task="cell_api",status="complete",revision=rev,gpu=first.p.gpu.profile["gpu"],
        fit=cut,validation_n=n-cut,first=first.plan.name,winner=best.plan.name,restored=True,
        endpoints=checked,strict=True,resident=True,checkpoint_bytes=nbytes,selection_s=best.selection_s,
        initial_decision=first.decision,continuation_decision=best.decision,
        max_abs=float(np.max(np.abs(native-ref))),changed=int((native.argmax(-1)!=ref.argmax(-1)).sum()),
        decisions=int(np.prod(native.shape[:-1])),continuations=[{k:r[k] for k in
        ("method","status","val_loss","steps","best_step","train_s","changed") if k in r} for r in evidence])
    if not all(r.get("steps",0)>0 for r in evidence[1:]) or len(evidence)!=2:raise ValueError("continuation")
    save(Path(root)/("cell_api-"+rev+".json"),data)
    from checkpoint_bundle import package
    package(root,"cell_api",rev)
    print("api",data["winner"],data["changed"],data["max_abs"],nbytes)

if __name__=="__main__":
    with threadpool_limits(limits=1):run(*sys.argv[1:])
