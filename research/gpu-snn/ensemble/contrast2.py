# SPDX-License-Identifier: Apache-2.0
"""Two unresolved controls: exact-state replay and an elapsed-time-only separation mask."""
import sys,json,time
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
import audio_tasks,events,evolve2,head2
from study2 import Trial
from device2 import Array
from device import wait


def temporal(seed):
    t=audio_tasks.load("separation",seed)
    n=t["ntrain"]
    f=n//(t["meta"]["train_speakers"]//2)  # primary held out the last pair
    valid=t["mask"][:f]
    y=t["y"][:f]
    total=valid.sum(0)[:,None]
    overall=y[valid].mean(0)
    prior=np.divide(y.sum(0),total,out=np.broadcast_to(overall,y.shape[1:]).copy(),where=total>0)
    # No mixture magnitude enters mask prediction. Reconstruct with the
    # identical complex mixture and score exactly the same held-out records.
    mask=np.broadcast_to(prior,t["y"][n:].shape)
    return dict(training=f,test=len(mask),**audio_tasks.metrics("separation",t,mask))


def compare(t,recipe,model):
    results=[]
    x=t.x[t.n:]
    for forced in (False,True):
        z=t.dev.job(x,**recipe,force_pages=forced)
        wait()
        start=time.perf_counter()
        t.dev.run(z)
        y=t.dev.read(z,model)
        wait()
        elapsed=time.perf_counter()-start
        results.append((z,y,elapsed))
    (a,y,aa),(b,q,bb)=results
    if a.p["mode"]!=0 or b.p["mode"]!=1: raise RuntimeError("both implementations are required")
    correct=y[:,-1].argmax(1)==t.Ytest.argmax(1)
    return dict(records=len(x),resident_seconds=aa,paged_seconds=bb,
                resident_live=a.live(),paged_live=b.p["page_live"],
                differing_messages=int(cp.count_nonzero(a["message"]!=b["message"])),
                differing_commands=int(cp.count_nonzero(a["commands"]!=b["commands"])) if a.j.loop else None,
                differing_scores=int(cp.count_nonzero(y!=q)),max_delta=float(cp.abs(y-q).max()),
                correct=int(correct.sum()))


def placement(seed):
    data=events.load("events",seed)
    dev=Array(seed)
    t=Trial("events",data,seed,dev,{},lambda:None)
    t.configure(504)
    local=t.recipe(1)
    base=t.execute(local)
    simple=head2.model(t,base,1,"upper")
    first=compare(t,local,simple)
    donors,_=evolve2.bridges(t,base,1)
    genes,_=evolve2.population(t,base,local,("evolution",))
    full=dict(local,link="learned",donors=donors,**evolve2.express(dev,genes["evolution"]))
    z=t.execute(full)
    core=head2.model(t,z,1,"hierarchy")
    ctrl,_=head2.controller(t,z,1,core,t.interval)
    return dict(gpu=dev.name,upper=first,full=compare(t,dict(full,loop=2,syn=ctrl),core))


if __name__=="__main__":
    rev,out=sys.argv[1:]
    with threadpool_limits(limits=1):
        result=dict(task="controls",revision=rev,seed=42,status="complete")
        result["placement"]=placement(42)
        print(result["placement"],flush=True)
        result["temporal"]=temporal(42)
        print(result["temporal"],flush=True)
        Path(out).write_text(json.dumps(result,allow_nan=False,sort_keys=True))
