# SPDX-License-Identifier: Apache-2.0
"""Paired host endpoint and matched baseline with unchanged weights and kernels."""
import json,sys,math,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from cell_panel import check_time
from cell_confirm import endpoint
from cells import REFERENCE
from engine3 import Engine
from cell_speed import bind
from contacts3 import Expert
from run3 import save,emit
from replay import prepare

def main(name,rev,origin,folder,finish):
    finish=float(finish);root=Path(folder)
    key="cells_"+name+"-"+origin
    d=json.loads((root/(key+".json")).read_text())
    if d["revision"]!=origin or d["status"]!="complete":raise ValueError("source")
    gpu=Engine(d["seed"],"cell_build",study=True)
    if gpu.profile["gpu"]!=d["device"]["gpu"]:raise ValueError("GPU")
    ds,get=endpoint(name,d);count=d["test_n"]
    ids=list(dict.fromkeys([REFERENCE.name,d["selection"]["any"],d["selection"]["batch_both"]]))
    task="host_"+name;dest=root/(task+"-"+rev+".json")
    report=dict(task=task,status="running",revision=rev,parent=origin,gpu=gpu.profile["gpu"],test_n=count,
        selected=ids,records=[])
    t0=time.monotonic()
    def model(tag):return Expert.load(root/("private-"+key)/(tag+".npz"),gpu)
    per_item={k:np.empty(count,np.int32) for k in ids}
    for size in sorted({1,d["plan"]["batch"]}):
        n=math.ceil(count/size)
        runners={};details={};modes=["original","outputs","both"]
        x=get(0,size)
        for alias in ids:
            check_time(finish)
            m=model(alias);bound,base_setup=bind(m,size,None,n)
            for mode in modes:
                start=time.monotonic()
                run,decision=prepare(bound,remaining=n,action=mode)
                if decision["used"]!=mode:raise RuntimeError(decision)
                label=(alias,mode)
                runners[label]=run
                a=run.predict(x)
                if mode=="original":expected=a
                elif not np.array_equal(a,expected):raise ArithmeticError("initial copy")
                details[label]=dict(prepare_s=base_setup,extra_s=time.monotonic()-start,**decision,
                    code=bound.kernel.profile["key"])
        # Rotate the ordering of all choices, then reverse it. Each actual
        # input is charged for host staging, replay and a private result.
        keys=list(runners)
        z={k:np.zeros((n,2),np.int64) for k in keys}
        hits={k:0 for k in ids}
        changes={k:dict(different=0,only_individual=0,only_packet=0) for k in ids}
        for i in range(n):
            check_time(finish)
            x=get(i*size,size)
            at=i%len(keys);order=keys[at:]+keys[:at]
            first={}
            for j,seq in enumerate([order,order[::-1]]):
                for k in seq:
                    call=runners[k].predict
                    before=time.perf_counter_ns();a=call(x);z[k][i,j]=time.perf_counter_ns()-before
                    if k[0] in first:
                        if not np.array_equal(first[k[0]],a):raise ArithmeticError("different endpoint")
                    else:first[k[0]]=a
            for alias,a in first.items():
                y=ds.test.y[i*size:(i+1)*size]
                ans=a[:len(y),-1].argmax(-1)
                hits[alias]+=int((ans==y).sum())
                if size==1:per_item[alias][i]=ans[0]
                else:
                    prev=per_item[alias][i*size:i*size+len(y)]
                    changes[alias]["different"]+=int((ans!=prev).sum())
                    changes[alias]["only_individual"]+=int(((prev==y)&(ans!=y)).sum())
                    changes[alias]["only_packet"]+=int(((prev!=y)&(ans==y)).sum())
        def ratio(k,base):
            a=z[k]/z[base]
            earlier=np.asarray([(keys.index(k)-i)%len(keys)<(keys.index(base)-i)%len(keys)
                                for i in range(n)])
            u=a[np.arange(n),np.where(earlier,0,1)]
            v=a[np.arange(n),np.where(earlier,1,0)]
            return dict(median=float(np.median(a)),orders=[float(np.median(p)) for p in (u,v)],
                        mean_us=float((z[k]-z[base]).mean()/1000.))
        for k in keys:
            alias,mode=k;prior=next(u for u in d["rows"] if u["name"]==alias)
            packet_correct=round(count*(1-prior["served_loss"]))
            if size==d["plan"]["batch"] and hits[alias]!=packet_correct:
                raise ValueError(("deployed batch metric changed",alias,hits[alias],packet_correct))
            row=dict(batch=size,requests=n,correct=hits[alias],previous_packet_correct=packet_correct,shape_changes=changes[alias] if size>1 else None,method=alias,mode=mode,exact=True,
                us=float(np.median(z[k])/1000.),avg_us=float(z[k].mean()/1000.),
                vs_original=ratio(k,(ids[0],"original")),vs_matched=ratio(k,(ids[0],mode)),
                vs_self=ratio(k,(alias,"original")),details=details[k])
            emit(size,alias,mode,hits[alias],packet_correct,round(row["us"],3),round(row["vs_original"]["median"],4),
                   round(row["vs_matched"]["median"],4))
            report["records"].append(row)
        save(dest,report)
        del runners,bound,run,call
    report.update(status="complete",elapsed_s=time.monotonic()-t0);save(dest,report)
    emit("complete",task,round(report["elapsed_s"],1))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
