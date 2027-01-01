# SPDX-License-Identifier: Apache-2.0
"""Count errors of every optimal edit alignment. Only pooled counts leave the host."""
from itertools import groupby
import sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from engine3 import Engine
from run3 import save
from contacts3 import Expert
from cells import REFERENCE
from tasks3 import load

def edits(ref,est):
    # At a fixed edit distance E, insertion I determines deletions D =
    # I + len(ref) - len(est) and substitutions E - I - D. Preserve
    # extrema at ties instead of imposing a preferred traceback.
    row=[(j,j,j) for j in range(len(est)+1)]
    for i,a in enumerate(ref):
        new=[(i+1,0,0)]
        for j,b in enumerate(est):
            diag,dl,dh=row[j];up,ul,uh=row[j+1];left,ll,lh=new[-1]
            v=[(diag+int(a!=b),dl,dh),(up+1,ul,uh),(left+1,ll+1,lh+1)]
            best=min(r[0] for r in v)
            new.append((best,min(r[1] for r in v if r[0]==best),max(r[2] for r in v if r[0]==best)))
        row=new
    e,lo,hi=row[-1];delta=len(ref)-len(est)
    return [e,lo,hi,lo+delta,hi+delta,e-2*hi-delta,e-2*lo-delta]

def profile(labels,masks,scores):
    counts=[];freq=np.zeros(10,int);matches=blanks=frames=0
    for z,mask,ref in zip(scores,masks,labels):
        raw=z[mask].argmax(-1)
        out=[k for k,_ in groupby(raw.tolist()) if k!=10]
        counts.append(edits(ref,out))
        freq+=np.bincount(out,minlength=10)
        matches+=int(ref==out);blanks+=int((raw==10).sum());frames+=len(raw)
    e,lo,hi,dl,dh,sl,sh=map(int,np.sum(counts,axis=0))
    return dict(total_digits=sum(map(len,labels)),utterances=len(labels),emitted=int(freq.sum()),
            exact=matches,frames=frames,blank_frames=blanks,
            distinct=int(np.count_nonzero(freq)),dominant_emissions=int(freq.max()),
            edits=e,insertions=[lo,hi],deletions=[dl,dh],substitutions=[sl,sh])

def main(parent,revision,folder):
    root=Path(folder);key="cells_speech-"+parent
    d=json.loads((root/(key+".json")).read_text())
    if d["revision"]!=parent or d["status"]!="complete":raise ValueError("parent")
    x,cut=load("speech",d["seed"]);n=x["ntrain"]
    gpu=Engine(d["seed"],"cell_build",study=True)
    rows={r["name"]:r for r in d["rows"]}
    out={}
    for name in dict.fromkeys([REFERENCE.name,*d["selection"].values()]):
        r=rows[name]
        m=Expert.load(root/("private-"+key)/(name+".npz"),gpu)
        s=m.prepare(len(x["x"])-n)
        if s.path!="resident":raise ValueError("service")
        res=profile(x["private"]["test"],x["mask"][n:],s.predict(x["x"][n:]))
        if res["edits"]/res["total_digits"]!=r["served_loss"]:raise ValueError("edit count")
        out[name]=res
        print(name,res,flush=True)
    save(root/("digit_edits-"+revision+".json"),dict(task="digit_edits",revision=revision,
        status="complete",parent=parent,results=out))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
