# SPDX-License-Identifier: Apache-2.0
"""Keep the recurrent equations and binary outputs fixed. Group shared-memory loads."""
import sys,json,math,time
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from cells import REFERENCE
from cell_confirm import endpoint
from cell_panel import check_time
from cell_speed import info
from run3 import save,emit
from contacts3 import Expert
from engine3 import Engine,ptr,sync
from resident3 import Kernel,Job

def activity(b,other):
    j=Job.from_buffer_copy(b.job)
    a=cp.empty((j.batch,j.ticks,64),cp.uint32)
    c=cp.empty_like(a)
    for target,kern in [(a,b.kernel),(c,other.kernel)]:
        bit=Kernel(kern.expert,only=5,vector=target is c)
        j.z=ptr(target)
        bit.launch(j,5,bit.layout(5,j.batch)["threads"])
    if not cp.array_equal(a,c):raise ValueError("spike mismatch")
    return int(a.size)

def capture(b):
    s=cp.cuda.Stream(non_blocking=True)
    sync()
    with s:
        s.begin_capture()
        try:b.run()
        finally:g=s.end_capture()
        g.launch(s);s.synchronize()
    return g

def kernel_time(g,n):
    a=cp.cuda.Event();b=cp.cuda.Event()
    a.record()
    for _ in range(n):g.launch(cp.cuda.get_current_stream())
    b.record();b.synchronize()
    return float(cp.cuda.get_elapsed_time(a,b)*1000./n)

def main(name,rev,origin,folder,finish):
    root=Path(folder);finish=float(finish)
    key="cells_"+name+"-"+origin
    d=json.loads((root/(key+".json")).read_text())
    if d["revision"]!=origin or d["status"]!="complete":raise ValueError("panel")
    gpu=Engine(d["seed"],"cell_build",study=True)
    if gpu.profile["gpu"]!=d["device"]["gpu"]:raise ValueError("changed hardware")
    ds,get=endpoint(name,d);total=d["test_n"]
    selected=d["selection"]["any"]
    def load(k):return Expert.load(root/("private-"+key)/(k+".npz"),gpu)
    m=load(selected);ref=load(REFERENCE.name)
    if not m.slow or not m.p.end:raise ValueError("need a selected terminal adaptive model")
    result=dict(task="loads_"+name,status="measuring",parent=origin,revision=rev,gpu=gpu.profile["gpu"],
         test_n=total,selected=selected,records=[])
    dest=root/(result["task"]+"-"+rev+".json");start=time.monotonic()
    ids=["lif","scalar","vector"];n=math.ceil(math.sqrt(d["validation_n"]))
    kernels={k:Kernel(ref if k=="lif" else m,only=4,vector=k=="vector") for k in ids}
    for b in sorted({1,d["plan"]["batch"]}):
        check_time(finish)
        x=get(0,b)
        bound={k:z.bind(b) for k,z in kernels.items()}
        detail={};graphs={}
        for k,s in bound.items():
            s.load(x);s.capture()
            s.predict(x)
            graphs[k]=capture(s)
            detail[k]=info(s)
            detail[k]["setup_compile_s"]=s.kernel.profile["compile_s"]
        words=activity(bound["scalar"],bound["vector"])
        for k in ids+ids[::-1]:
            detail[k].setdefault("recurrent_us",[]).append(kernel_time(graphs[k],n))
        count=math.ceil(total/b)
        timings={k:np.empty((count,2),np.int64) for k in ids}
        correct={k:0 for k in ids}
        for i in range(count):
            check_time(finish);x=get(i*b,b)
            order=ids[i%3:]+ids[:i%3]
            answers={}
            for j,seq in enumerate([order,order[::-1]]):
                for k in seq:
                    run=bound[k].predict
                    t=time.perf_counter_ns();a=run(x);timings[k][i,j]=time.perf_counter_ns()-t
                    if j==0:answers[k]=a
            if not np.array_equal(answers["scalar"],answers["vector"]):raise ValueError("logits differ")
            y=ds.test.y[i*b:(i+1)*b]
            for k in ids:correct[k]+=int((answers[k][:len(y),-1].argmax(-1)==y).sum())
        def paired(a,z):
            q=timings[a]/timings[z]
            before=np.asarray([(ids.index(a)-i)%3<(ids.index(z)-i)%3 for i in range(count)])
            order=[float(np.median(q[np.arange(count),np.where(before,p,1-p)])) for p in (0,1)]
            return dict(median=float(np.median(q)),orders=order)
        for k in ids:
            detail[k].update(us=float(np.median(timings[k])/1000.),correct=correct[k])
            emit(b,k,detail[k]["layout"],detail[k]["recurrent_us"],round(detail[k]["us"],3))
        u=dict(batch=b,requests=count,exact_logits=True,compared_words=words,core_replays=n,
            detail=detail,vs_scalar=paired("vector","scalar"),vs_lif=paired("vector","lif"),
            scalar_vs_lif=paired("scalar","lif"))
        result["records"].append(u)
        emit("ratio",b,u["vs_scalar"],u["vs_lif"])
        save(dest,result)
    result.update(status="complete",elapsed_s=time.monotonic()-start)
    save(dest,result)
    emit("complete",name,round(result["elapsed_s"],2))

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
