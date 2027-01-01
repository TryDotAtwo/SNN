# SPDX-License-Identifier: Apache-2.0
"""Overlap independent fits of a small batch on one device, never the timing phase."""
import os,time,sys,json,gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cupy as cp
from threadpoolctl import threadpool_limits
from engine3 import N,sync
from cell_panel import run,one_fit,save,emit

PARENT="3a1cedec63df23fe953e8c072bca7689c63e2453"

def parallelize(ds,plans,rep,private,finish,record):
    if ds.native:return
    q=ds.q;g=q.gpu
    rows=rep["rows"]
    left=[s for s in plans if s.name not in {r["name"] for r in rows}]
    if len(left)<2 or not cp.cuda.runtime.getDeviceProperties(gpu_id())["concurrentKernels"]:return
    sync()
    # Coexistence estimate from forward/backward history, output, credit,
    # mixed input and adjoint, live reduction scratch and Adam arrays.
    b,t=q.batch,q.t
    width=max(s.banks for s in left)*32
    fixed=q.encoder.size+q.head.size+g.base.size+3*N+32*width
    live=4*(12*fixed+b*(t*(N+N//16+3*32+q.d+2*width+4*q.k)
        +q.h*(3*N+4*q.k)+N*(q.segment+3)+g.base.size))
    prev=max((r.get("pool_observed",0) for r in rows if r.get("concurrent",1)==1),default=0)
    need=max(live,prev+8*b*t*width)
    cp.get_default_memory_pool().free_all_blocks()
    free=cp.cuda.runtime.memGetInfo()[0]
    slots=min(len(left),len(os.sched_getaffinity(0)),g.sms//b,free//need)
    if slots<2:return
    # Shared read-only problem. Each lane of work owns a stream, optimizer,
    # live states and checkpoint. The main thread alone writes the report.
    before=time.monotonic()
    stats=dict(slots=slots,bytes_per_fit_estimate=need,free_at_start=free,
               completed_before=len(rows),deferred=[],completed=0)
    rep.setdefault("overlap",[]).append(stats)
    emit("concurrency",stats)
    record()
    def worker(stream,subset):
        with cp.cuda.Device(device),stream:
            for plan in subset:
                try:
                    r=one_fit(ds,plan,private,finish)
                except (ArithmeticError,FloatingPointError) as e:
                    r=dict(name=plan.name,path=plan.path,status=type(e).__name__,
                           elapsed_s=time.monotonic()-before)
                except cp.cuda.memory.OutOfMemoryError:
                    messages.put((plan.name,None))
                    continue
                r["concurrent"]=slots
                messages.put((plan.name,r))
    from queue import SimpleQueue
    messages=SimpleQueue()
    device=gpu_id()
    def commit():
        while not messages.empty():
            name,r=messages.get()
            if r is None:
                stats["deferred"].append(name)
                continue
            rows.append(r)
            stats["completed"]+=1
            stats["elapsed_s"]=time.monotonic()-before
            emit("joint",ds.name,len(rows),name,r["status"],r.get("val_loss"),round(stats["elapsed_s"],2))
            record()
    from concurrent.futures import wait,FIRST_COMPLETED
    with ThreadPoolExecutor(slots) as threads:
        streams=[cp.cuda.Stream(non_blocking=True) for _ in range(slots)]
        def single(i):
            worker(streams[i],left[i::slots])
        todo={threads.submit(single,i) for i in range(slots)}
        # Checkpoint as results arrive even if all threads have long queues.
        while todo:
            if not messages.empty():commit()
            ready,todo=wait(todo,timeout=1.,return_when=FIRST_COMPLETED)
            for f in ready:f.result()
        commit()
    for s in streams:s.synchronize()
    rows.sort(key=lambda r:rep["policies"].index(r["name"]))
    stats["elapsed_s"]=time.monotonic()-before
    record()
    gc.collect();cp.get_default_memory_pool().free_all_blocks()
    emit("pool complete",stats)

def gpu_id():return cp.cuda.runtime.getDevice()

def main(name,revision,folder,finish):
    # The only change relative to PARENT is scheduling. Retain completed
    # rows and their actual timing, never resume a partial optimizer state.
    key="cells_"+name+"-"
    root=Path(folder);out=root/(key+revision+".json")
    old=root/(key+PARENT+".json")
    if not out.exists() and old.exists() and revision!=PARENT:
        d=json.loads(old.read_text())
        if d["revision"]!=PARENT or d["status"]!="training" or d["paths"]:raise ValueError("resume phase")
        d.update(parent=PARENT,rows_from_parent=len(d["rows"]),revision=revision,
                 resume_gap_s=max(0.,time.time()-old.stat().st_mtime))
        new=root/("private-"+key+revision)
        origin=root/("private-"+key+PARENT)
        if not new.exists():new.symlink_to(origin,target_is_directory=True)
        if not new.samefile(origin):raise ValueError("checkpoint directory")
        save(out,d)
    run(name,revision,folder,float(finish),parallelize=parallelize)

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
