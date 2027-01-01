# SPDX-License-Identifier: Apache-2.0
"""Reconstructable trained hierarchy and fixed-shape evaluation adapter."""
from types import SimpleNamespace
from pathlib import Path
import io,json,re,zipfile
import numpy as np
import cupy as cp
from bank7 import Bank
from peers import Peer
from contacts3 import Expert
from upper7 import Hierarchy,ClosedHierarchy
from checkpoint_bundle import clean

FIELDS=("mu","sd","y0","ys","centre","controller","inp","law","recurrent","head")
TASKS="image series forecast speech separation memory anomaly control symbol events".split()

class Ensemble:
    hierarchy_service=True
    def __init__(self,experts,upper,controller,period,width,link,mode):
        self.experts=list(experts)
        self.upper=upper
        self.controller=controller
        self.period=int(period)
        self.width=int(width)
        self.link=bool(link)
        self.mode=mode
        self.p=self.experts[0].p
        self.cache={}
        if mode not in ("off","address","rotate"):raise ValueError("return mode")
        if self.period<1 or self.period>self.p.t or not 1<=width<=32 or len(self.experts)%width:
            raise ValueError("topology")

    def bind(self,batch,world=None):
        kw=dict(split=world is not None or self.period<self.p.t,roll=world is not None)
        bank=Bank(self.experts,batch,self.width,self.link,**kw)
        args=(bank,self.upper,self.period,self.controller,self.mode)
        return (Hierarchy(*args) if world is None else ClosedHierarchy(*args,world)).capture()

    def predict(self,x,w=None,world=None):
        if w is not None:raise ValueError("already bound weights")
        key=(len(x),None if world is None else (world[0],id(world[1])))
        if key not in self.cache:self.cache[key]=self.bind(len(x),world)
        return self.cache[key](x).get()

    def save(self,path,task,revision):
        if task not in TASKS or not re.fullmatch("[a-f0-9]{40}",revision):raise ValueError("provenance")
        path=Path(path)
        meta=dict(format=7,task=task,revision=revision,period=self.period,width=self.width,
                  link=self.link,mode=self.mode,lower=[],hidden=int(self.upper.h),
                  seed=int(self.upper.p.seed),kind="RadLIF")
        if self.upper.kind!="RadLIF":raise ValueError("unexpected upper layer")
        tmp=path.with_suffix(".part")
        with zipfile.ZipFile(tmp,"w") as z:
            index={}
            for expert in self.experts:
                if id(expert) not in index:
                    buf=io.BytesIO()
                    expert.save(buf);buf.seek(0)
                    name="lower_%d.npz"%len(index)
                    z.writestr(name,clean(buf,expert.name,False))
                    index[id(expert)]=name
                meta["lower"].append(index[id(expert)])
            m=self.upper
            values=(m.p.mu,m.p.sd,m.p.y0,m.p.ys,m.centre,self.controller,*m.params)
            arrays={k:cp.asnumpy(v) for k,v in zip(FIELDS,values)}
            if len(values)!=len(FIELDS) or any(v.dtype!=np.float32 or not np.isfinite(v).all()
                                               for v in arrays.values()):raise ValueError("upper tensors")
            buf=io.BytesIO();np.savez(buf,**arrays)
            z.writestr("upper.npz",buf.getvalue())
            z.writestr("manifest.json",json.dumps(meta,sort_keys=True))
        tmp.replace(path)
        return path

    @classmethod
    def load(cls,path,engine):
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read("manifest.json"))
            if meta["format"]!=7 or meta["kind"]!="RadLIF":raise ValueError("unsupported archive")
            bank={k:Expert.load(io.BytesIO(z.read(k)),engine) for k in set(meta["lower"])}
            experts=[bank[k] for k in meta["lower"]]
            with np.load(io.BytesIO(z.read("upper.npz")),allow_pickle=False) as a:
                if set(a.files)!=set(FIELDS):raise ValueError("upper fields")
                mu,sd,y0,ys,centre,controller,*params=[cp.asarray(a[k]) for k in FIELDS]
        p=SimpleNamespace(**vars(experts[0].p))
        p.seed=meta["seed"];p.d=len(experts)*p.k
        if p.end:p.t=(p.t+meta["period"]-1)//meta["period"]
        p.mu,p.sd,p.y0,p.ys=mu,sd,y0,ys
        upper=Peer(p,"RadLIF",hidden=meta["hidden"])
        if any(x.shape!=y.shape or x.dtype!=y.dtype for x,y in zip(params,upper.params)):
            raise ValueError("upper layout")
        upper.params=params;upper.centre=centre
        return cls(experts,upper,controller,meta["period"],meta["width"],meta["link"],meta["mode"])

def save_checked(model,folder,task,revision,tag,examples,world=None):
    """Materialize one trained candidate and compare identical service shapes.
    Use validation records only. Never serialize these records or predictions.
    """
    if not re.fullmatch(r"[a-z0-9_]+",tag):raise ValueError("candidate tag")
    if len(examples)==0:raise ValueError("empty validation packet")
    path=Path(folder)/f"weights_ensemble_{task}_{tag}-{revision}.zip"
    model.save(path,task,revision)
    restored=Ensemble.load(path,model.p.gpu)
    report=[]
    for live in ([None] if world is None else [None,world]):
        for b in dict.fromkeys((1,len(examples))):
            x=examples[:b,:1] if live else examples[:b]
            original=model.predict(x,world=live)
            other=restored.predict(x,world=live)
            if not np.isfinite(original).all() or not np.array_equal(original,other):
                raise ArithmeticError(("reload changed served output",b,bool(live)))
            report.append(dict(batch=b,closed=bool(live),exact=True))
            restored.cache.clear()
    return dict(file=path.name,bytes=path.stat().st_size,reload=report)

def verify_public(folder,snapshot,names):
    """Run on the originating GPU after HF publication, before host release."""
    import hashlib,urllib.request
    from engine3 import Engine
    if not re.fullmatch("[a-f0-9]{40}",snapshot):raise ValueError("HF revision")
    for name in names:
        match=re.fullmatch(r"weights_ensemble_([a-z]+)_[a-z0-9_]+-([a-f0-9]{40})\.zip",name)
        if not match or match[1] not in TASKS:raise ValueError("archive")
        url=("https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"+
             snapshot+"/research/gpu-snn/ensemble/generation7/"+name)
        with urllib.request.urlopen(url,timeout=60) as f:data=f.read()
        path=Path(folder)/name
        if hashlib.sha256(data).digest()!=hashlib.sha256(path.read_bytes()).digest():
            raise ValueError("HF bytes differ")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            meta=json.loads(z.read("manifest.json"))
        if (meta["task"],meta["revision"])!=match.groups():raise ValueError("provenance")
        engine=Engine(meta["seed"],"cell_build",study=True)
        restored=Ensemble.load(io.BytesIO(data),engine)
        print("RESTORED",name,len(data),len(restored.experts),restored.upper.h,flush=True)
        del restored,engine

if __name__=="__main__":
    import sys
    verify_public(sys.argv[1],sys.argv[2],sys.argv[3:])
