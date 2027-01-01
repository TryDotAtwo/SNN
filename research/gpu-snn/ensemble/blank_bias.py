# SPDX-License-Identifier: Apache-2.0
"""One fitted readout bias for greedy CTC. Never use the test length or a test transcript to fit it."""
from itertools import groupby
from pathlib import Path
import sys,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from audio_tasks import _distance
from digit_edits import profile
from cells import REFERENCE
from contacts3 import Expert
from engine3 import Engine
from tasks3 import load
from run3 import save,emit
from cell_panel import check_time

def calibrate(truth,mask,scores):
    """Enumerate all interval decisions of an additive last-class logit.
    Work per transition is confined to the affected validation utterance.
    Exact real-score sweep, then re-evaluate the actual exported FP32 bias.
    """
    z=scores[mask];blank=z.shape[-1]-1
    labels=z[:,:blank].argmax(-1)
    margin=z[np.arange(len(z)),labels].astype(float)-z[:,blank].astype(float)
    if not np.isfinite(margin).all():raise ValueError("nonfinite score")
    group=np.repeat(np.arange(len(truth)),mask.sum(1))
    boundaries=np.r_[0,mask.sum(1).cumsum()]
    ids=np.argsort(-margin)
    def offset(i):
        if i==0:return max(0.,float(margin[ids[0]])+1.)
        upper=margin[ids[i-1]]
        if i==len(ids):return min(0.,float(upper))
        lower=margin[ids[i]]
        return 0. if lower<0<=upper else float((lower+upper)/2.)
    raw=np.full(len(margin),blank)
    costs=list(map(len,truth));loss=sum(costs)
    index=0;trials=1;best=(loss,abs(offset(0)),offset(0))
    while index<len(ids):
        x=margin[ids[index]];changed=set()
        while index<len(ids) and margin[ids[index]]==x:
            j=ids[index];raw[j]=labels[j];changed.add(group[j]);index+=1
        for g in changed:
            decoded=[k for k,_ in groupby(raw[boundaries[g]:boundaries[g+1]].tolist()) if k!=blank]
            v=_distance(truth[g],decoded)
            loss+=v-costs[g];costs[g]=v
        delta=offset(index)
        best=min(best,(loss,abs(delta),delta));trials+=1
    return dict(sweep_edits=best[0],shift=best[2],regions=trials)

def main(rev,parent,ctc,folder,finish):
    root=Path(folder);finish=float(finish)
    def source(key):
        a=json.loads((root/(key+".json")).read_text())
        if a["status"]!="complete":raise ValueError("incomplete")
        return a
    frames=source("cells_speech-"+parent);other=source("alignment-"+ctc)
    if other["parent"]!=parent:raise ValueError("incompatible transcript source")
    task="blank_bias";dest=root/(task+"-"+rev+".json")
    seed=frames["seed"];data,u=load("speech",seed);n=data["ntrain"]
    gpu=Engine(seed,"cell_build",study=True)
    if frames["device"]["gpu"]!=gpu.profile["gpu"]:raise ValueError("device")
    truth=data["private"]["episodes"][u:n];mask=data["mask"]
    start=time.monotonic()
    out=dict(task=task,revision=rev,status="calibration",parent=parent,ctc=ctc,
             gpu=gpu.profile["gpu"],rows={},validation_n=n-u,test_n=len(data["x"])-n)
    jobs={}
    def session(folder,name,shift,count):
        m=Expert.load(folder/(name+".npz"),gpu)
        m.weights[2][-1,-1]+=np.float32(shift)
        s=m.prepare(count)
        if s.path!="resident":raise ValueError("service")
        return s
    for kind,panel in [("frame",dict(choices=frames["selection"],rows=frames["rows"])),*other["objectives"].items()]:
        path=root/(("private-cells_speech-"+parent) if kind=="frame" else ("private-"+kind+"-"+ctc))
        for name in dict.fromkeys([REFERENCE.name,*panel["choices"].values()]):
            check_time(finish)
            k=kind+"/"+name;began=time.monotonic()
            a=next(r for r in panel["rows"] if r["name"]==name)
            key=frames["paths"][a["path"]]["records"][0]["code"]
            s=session(path,name,0.,n-u)
            z=s.predict(data["x"][u:n]);before=profile(truth,mask[u:n],z)
            del s
            fit=calibrate(truth,mask[u:n],z)
            s=session(path,name,fit["shift"],n-u)
            if key!=s.kernel.profile["key"]:raise ValueError("different binary")
            calibrated=profile(truth,mask[u:n],s.predict(data["x"][u:n]))
            del s
            if calibrated["edits"]>=before["edits"]:delta=0.;calibrated=before
            else:delta=fit["shift"]
            out["rows"][k]=dict(estimate=fit,delta=delta,validation=calibrated,original_validation=before,
                 original_error=a["served_loss"] if kind=="frame" else a["test_loss"],
                 binary=key,roles=[q for q,v in panel["choices"].items() if v==name],
                 calibration_s=time.monotonic()-began)
            jobs[k]=(path,name);emit("calibrated",k,calibrated["edits"])
    out["status"]="frozen";save(dest,out)
    for k,(path,name) in jobs.items():
        check_time(finish);r=out["rows"][k]
        s=session(path,name,r["delta"],out["test_n"])
        if s.kernel.profile["key"]!=r["binary"]:raise ValueError("changed binary")
        r["test"]=profile(data["private"]["test"],mask[n:],s.predict(data["x"][n:]))
        del s
        emit(k,round(r["delta"],4),r["validation"]["edits"],r["test"]["edits"],r["test"]["emitted"],r["test"]["exact"])
    out.update(status="complete",elapsed_s=time.monotonic()-start)
    save(dest,out)
    emit("complete",task,len(jobs),round(out["elapsed_s"],2))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
