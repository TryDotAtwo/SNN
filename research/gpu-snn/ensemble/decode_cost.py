# SPDX-License-Identifier: Apache-2.0
"""One recurrent warp per request. Parallelize the dense readout across a CTA."""
from pathlib import Path
import copy,sys,time,json,math
import cupy as cp
import numpy as np
from threadpoolctl import threadpool_limits
from engine3 import Engine,N,F,ptr,sync
from run3 import save,emit,world_for
from train3 import Problem,timed
from peer_run import reload_private,check_time
from resident3 import Kernel,Bound,Job
from contacts3 import Expert
from bench_resident3 import graph_times
import tasks3

PARENT="fa456c48a4f8ed488e083aba92ed6ee430116d3d"

def compare(kernel,b,world,raw,count):
    p=kernel.p
    team=kernel.bind(b,world)
    ordinary=copy.copy(team)
    ordinary.kind=6
    ordinary.width=kernel.layout(6,b)["threads"]
    a=raw[:b].copy()
    a[:,1:]=0.
    team.load(a)
    team.capture();ordinary.capture()
    first=ordinary.predict(a)
    other=team.predict(a)
    if not np.array_equal(first,other):raise ValueError("different logits in cooperative rollout")
    # Replay only for the diagnostic lower bound. The full implementations
    # never see the trajectory: each gets the very same first symbol.
    tokens=cp.asarray(first[:,:-1].argmax(-1))
    replay=cp.empty((b,p.t,32),F)
    replay[:,0]=team.drive[:,0]
    # Same encoder and already observed choices from the single-warp rollout.
    replay[:,1:]=cp.tanh(team.a[tokens]+team.a[-1])
    bits=cp.empty((b,p.t,64),cp.uint32)
    job=Job()
    job.batch=b;job.ticks=p.t;job.portal=p.gpu.portal;job.x=ptr(replay);job.z=ptr(bits)
    width=kernel.layout(5,b)["threads"]
    def bare():kernel.launch(job,5,width)
    def runtime(service):
        measurements=[]
        for _ in range(count):
            start=time.perf_counter()
            service.predict(a)
            measurements.append(time.perf_counter()-start)
        return dict(median_s=float(np.median(measurements)),mean_s=float(np.mean(measurements)))
    times=graph_times({"core_packed":bare,"serial":ordinary.pipeline,"cooperative":team.pipeline},count)
    return dict(batch=b,repeat=count,times=times,
                host={key:runtime(service) for key,service in (("serial",ordinary),("cooperative",team))},
                layout=dict(cooperative=kernel.team_layout(b),serial=kernel.layout(6,b),core_packed=kernel.layout(5,b)),
                logits=first.size,equal=True)

def run(revision,folder,finish):
    root=Path(folder);tic=timed()
    check_time(finish)
    tag="symbol-"+PARENT
    anchor=json.loads((root/(tag+".json")).read_text())
    seed=anchor["seed"];gpu=Engine(seed,"warp_build")
    d,cut=tasks3.load("symbol",seed)
    n=d["ntrain"]
    p=Problem(gpu,d["x"],d["y"],d["mask"],cut,seed,d["family"])
    if anchor["plan"]!=p.description() or d["meta"]!=anchor["source"]:raise ValueError("wrong source")
    p.centre_readout()
    selected=anchor["selection"]["warp"]["choice"]
    w=reload_private(root/("private-"+tag)/selected,None,selected)
    expert=Expert(p,w,selected)
    k=Kernel(expert,cooperative=True)
    env=world_for("symbol",d)
    x=d["x"][cut:n]
    rows=[]
    for b in sorted({1,min(len(x),p.batch)}):
        check_time(finish)
        # Mirror both timing orders. A fixed number of rollouts comparable
        # to the validation workload limits launch noise at both batch sizes.
        count=max(1,math.ceil(math.sqrt(len(x))))
        row=compare(k,b,env,x,count)
        emit("measure",row)
        rows.append(row)
    out=dict(task="decode_symbol",status="complete",revision=revision,parent=PARENT,
             method=selected,seed=seed,ticks=p.t,classes=p.k,device=gpu.profile["gpu"],
             kernel=k.profile,rows=rows,elapsed_s=timed()-tic)
    save(root/("decode_symbol-"+revision+".json"),out)

if __name__=="__main__":
    with threadpool_limits(limits=1):run(*sys.argv[1:3],float(sys.argv[3]))
