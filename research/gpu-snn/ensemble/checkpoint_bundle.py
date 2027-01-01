# SPDX-License-Identifier: Apache-2.0
"""Publish only declared model tensors and a reload manifest. No traces or inputs."""
import io,json,re,sys,zipfile,hashlib
from pathlib import Path
import numpy as np

BASE="lif-0-fast-factor"
PEERS={"LIF","RLIF","adLIF","RadLIF"}
RULE=r"(lif|soft|spike|pre|post|voltage|softpre)-(0|1|4|62)-(fast|box)-(factor|direct)"
CONFIG={"d","k","t","h","cls","end","increment","name","portal","format"}
FIXED={"mu","sd","y0","ys","centre","w0","w1","w2","config"}

def clean(path,model,peer):
    with np.load(path,allow_pickle=False) as a:
        data={k:a[k] for k in a.files}
    if peer:
        if set(data)!={"w0","w1","w2","w3","centre"}:raise ValueError("peer fields")
    else:
        cfg=json.loads(str(data["config"]))
        if set(cfg)!=CONFIG or cfg["format"]!=3 or cfg["name"]!=model:raise ValueError("configuration")
        if not re.fullmatch(RULE,model):raise ValueError("plan")
        if any(type(v) not in (int,float,bool) for k,v in cfg.items() if k!="name"):raise ValueError("scalar fields")
        law,banks,_,_=model.split("-")
        want=FIXED|({"mix"} if int(banks) else set())|({"adapt"} if law not in {"lif","soft"} else set())
        if set(data)!=want:raise ValueError("expert fields")
        data["config"]=np.asarray(json.dumps(cfg,sort_keys=True,allow_nan=False))
    for k,v in data.items():
        if k!="config" and (v.dtype!=np.float32 or not np.isfinite(v).all()):raise ValueError("weight type "+k)
    out=io.BytesIO();np.savez(out,**data)
    return out.getvalue()

def package(root,task,rev):
    root=Path(root)
    if not re.fullmatch("[a-f0-9]{40}",rev):raise ValueError("revision")
    initial=task.startswith("initial_shape_")
    if initial:task=task[len("initial_"):]
    if not re.fullmatch("shape_[a-z]+|cell_api",task):raise ValueError("task")
    key=task+"-"+rev
    d=json.loads((root/(key+".json")).read_text())
    if d["task"]!=task or (not initial and d["status"]!="complete") or d["revision"]!=rev:raise ValueError("incomplete")
    folder=root/("private-"+key)
    if initial:
        if BASE not in d["fits"]:raise ValueError("base fit unavailable")
        rows={BASE:BASE}
    elif task=="cell_api":
        rows={"initial":d["first"],"continued":d["winner"]}
    else:
        rows={k:k for k in d["fits"]}
        if BASE not in rows or set(rows)!=set(d["choices"].values()):raise ValueError("missing checkpoints")
    manifest=dict(task="image" if task=="cell_api" else task[6:],report=key+".json",
        revision=rev,seed=d.get("seed",42),checkpoint="selected weights, optimizer reset",
        code="https://github.com/TryDotAtwo/SNN/tree/"+rev+"/research/gpu-snn/ensemble",
        license="CC BY 4.0",models={})
    manifest["scope"]="initial" if initial else "complete"
    dest=root/("weights_"+("initial_" if initial else "")+key+".zip")
    with zipfile.ZipFile(dest.with_suffix(".tmp"),"w") as z:
        def put(name,content):
            zi=zipfile.ZipInfo(name,(2027,1,1,0,0,0))
            z.writestr(zi,content,compress_type=zipfile.ZIP_DEFLATED)
        for k,plan in rows.items():
            peer=plan in PEERS
            if k not in PEERS|{"initial","continued"} and not re.fullmatch(RULE,k):raise ValueError("bad name")
            name=k+".npz";data=clean(folder/name,plan,peer)
            put(name,data)
            manifest["models"][k]=dict(plan=plan,file=name,peer=peer,
                normalization=BASE if peer else k,step=d.get("fits",{}).get(k,{}).get("best_step"))
        put("manifest.json",json.dumps(manifest,indent=2,sort_keys=True).encode())
    dest.with_suffix(".tmp").replace(dest)
    return dest

def restore(archive,label,engine):
    """Return (expert,None) or (peer,weights) without access to the training data."""
    from contacts3 import Expert
    from types import SimpleNamespace
    with zipfile.ZipFile(archive) as z:
        meta=json.loads(z.read("manifest.json"));row=meta["models"][label]
        original=meta["models"][row["normalization"]]
        expert=Expert.load(io.BytesIO(z.read(original["file"])),engine)
        if not row["peer"]:return expert,None
        import cupy as cp
        from peers import Peer
        from engine3 import N
        p=SimpleNamespace(**vars(expert.p))
        p.seed=meta["seed"];p.encoder=SimpleNamespace(size=(p.d+1)*32)
        p.head=SimpleNamespace(size=(N+1)*p.k)
        model=Peer(p,row["plan"])
        with np.load(io.BytesIO(z.read(row["file"])),allow_pickle=False) as a:
            model.centre=cp.asarray(a["centre"])
            weights=tuple(cp.asarray(a["w"+str(i)]) for i in range(4))
        if model.h!=weights[0].shape[1]:raise ValueError("unsupported peer width on this device")
        return model,weights

if __name__=="__main__":
    p=package(*sys.argv[1:])
    print("ARCHIVE",json.dumps(dict(size=p.stat().st_size,oid=hashlib.sha256(p.read_bytes()).hexdigest())))
