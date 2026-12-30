# SPDX-License-Identifier: Apache-2.0
"""Measure raw source, register-only state evolution and answers on the same GPU."""
import time,sys,math,json,ctypes as ct
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from contacts3 import Expert,Engine
from resident3 import Kernel,Job,ptr,F,N,sync,choice
from run3 import save,world_for,emit
import tasks3

TRAIN="903cc54652f38766710a24889ab02726d47c68bd"

def timed():
    sync()
    return time.perf_counter()

def graph_times(ops,count):
    # Mirror the launch order to expose drift. Record a real validation-set
    # length of repeated commands in each direction to amortize event edges.
    sync()
    stream=cp.cuda.Stream(non_blocking=True)
    data={k:[] for k in ops}
    with stream:
        graphs={}
        for key,f in ops.items():
            f();stream.synchronize()
            stream.begin_capture()
            try:
                for i in range(count):f()
            finally:graphs[key]=stream.end_capture()
            graphs[key].launch(stream);stream.synchronize()
        for names in (list(ops),list(reversed(ops))):
            for name in names:
                a,b=cp.cuda.Event(),cp.cuda.Event()
                a.record(stream)
                graphs[name].launch(stream)
                b.record(stream);b.synchronize()
                data[name].append(cp.cuda.get_elapsed_time(a,b)*.001/count)
    return data

def mean(row,key):return sum(row[key])/len(row[key])

def source_match(gpu,ticks,repeat):
    from types import SimpleNamespace
    expert=SimpleNamespace(p=SimpleNamespace(gpu=gpu),weights=(gpu.base,None,None,None,None))
    k=Kernel(expert)
    cap=min(k.layout(i,1)["max_warps_per_sm"] for i in range(3))
    report=[]
    for batch in (1,gpu.sms*cap):
        dense=cp.tile(gpu.base[:6400],batch)
        js=[];ops={};owned=[];layouts={}
        for mode,name in enumerate(("original","fixed","variable")):
            j=Job();j.batch=batch;j.ticks=ticks
            # The source's plan is zero because its inter-warp route is disabled.
            z=cp.zeros(batch*N+68,cp.uint32);v=cp.empty(batch*N,F)
            j.w=ptr(dense);j.z=ptr(z);j.answers=ptr(v)
            info=layouts[name]=k.layout(mode,batch)
            op=lambda j=j,mode=mode,block=info["threads"]:k.launch(j,mode,block)
            op()
            ops[name]=op;js.append(j);owned.append((v,z))
        for v,z in owned[1:]:
            if not bool(cp.array_equal(z,owned[0][1])) or not bool(cp.array_equal(v,owned[0][0])):
                raise ArithmeticError(("different source trajectory",int((z!=owned[0][1]).sum()),
                    float(abs(v-owned[0][0]).max())))
        costs=graph_times(ops,repeat)
        row=dict(batch=batch,ticks=ticks,layouts=layouts,cost=costs,equal_terminal_voltage_and_spikes=True,
                 ratio_variable=mean(costs,"variable")/mean(costs,"original"),
                 ratio_fixed=mean(costs,"fixed")/mean(costs,"original"))
        report.append(row)
        emit("source",batch,ticks,costs,row["ratio_variable"])
    return report

def serving(task,data,engine,path,name,test,world,repeat):
    load_start=timed()
    model=Expert.load(path,engine)
    load_s=timed()-load_start
    begin=timed()
    kernel=Kernel(model);p=model.p
    pack_s=timed()-begin
    # Use whole closed rollouts only where the task requires interaction.
    x=data["x"][test:]
    batch=min(len(x),engine.wave)
    issue=kernel.bind(1,world)
    issue.load(x[:1])
    t=timed();issue.capture();capture_s=timed()-t
    # Warm both implementations before timing single application calls.
    expected=model.predict(x[:1],world)
    got=issue.predict(x[:1])
    t=timed()
    model.predict(x[:1],world);middle=timed()
    issue.predict(x[:1]);last=timed()
    host=dict(generic=middle-t,resident=last-middle)
    # Check every held-out record without archiving inputs or outputs.
    differences=0;decisions=0;max_abs=0.;max_output=0.;bit_exact=True;total=0.
    def compare(a,b):
        nonlocal differences,decisions,max_abs,max_output,bit_exact
        if not np.isfinite(b).all():raise ArithmeticError("nonfinite inference")
        max_abs=max(max_abs,float(np.max(np.abs(a-b))))
        max_output=max(max_output,float(np.max(np.abs(a))))
        bit_exact=bit_exact and bool(np.array_equal(a,b))
        if p.cls:
            differences+=int((a.argmax(-1)!=b.argmax(-1)).sum())
            decisions+=a.shape[0]*a.shape[1]
    compare(expected,got)
    outputs=[];reference=[]
    for lo in range(0,len(x),batch):
        q=x[lo:lo+batch]
        b=kernel.bind(len(q),world)
        b.load(q);b.capture()
        a=model.predict(q,world)
        tick=timed();z=b.predict(q);total+=timed()-tick
        compare(a,z)
        outputs.append(z);reference.append(a)
    if world is None:
        def score(z,beta=None):
            return tasks3.evaluate_split(task,data,test,len(data["x"]),z,None,beta)
        if task=="symbol":
            # Retain the validation-only calibration of the generic model.
            val=data["x"][tasks3._cut(data):test]
            pred=model.predict(val)
            _,_,beta=tasks3.evaluate_split(task,data,tasks3._cut(data),test,pred)
        else:beta=None
        baseline=score(np.concatenate(reference),beta)[1];measured=score(np.concatenate(outputs),beta)[1]
    else:
        key="cost" if task=="control" else "state_rmse"
        from evaluate import subset,physical
        group=subset(data,test,len(data["x"]))
        baseline=physical.metrics(task,group,np.concatenate(reference))[key]
        measured=physical.metrics(task,group,np.concatenate(outputs))[key]
    # Skip the dense history. In interactive tasks the recurrence and the
    # readout cannot be separated without changing what is fed back.
    ops={"input":issue.encode,"response":issue.pipeline}
    if world is None:
        state=Job.from_buffer_copy(issue.job)
        raw=cp.empty((1,N),F);spikes=cp.empty((1,N),cp.uint32)
        state.answers=ptr(raw);state.z=ptr(spikes)
        ops["only_state"]=lambda:kernel.launch(state,3,issue.core_width)
        ops["with_output"]=issue.run
        if issue.kind==5:ops["decode"]=issue.decode
    else:ops["closed_loop"]=issue.run
    cost=graph_times(ops,repeat)
    # Downstream timings use the graph for an already resident batch.
    many=kernel.bind(batch,world);many.load(x[:batch])
    device=graph_times({"batch":many.pipeline},max(1,math.ceil(repeat/batch)))
    setup=pack_s+capture_s
    saving=host["generic"]-host["resident"]
    # A positive margin is necessary, not a guarantee across traffic patterns.
    breakeven=None if saving<=0 else math.floor(setup/saving)+1
    verified=(differences==0 and (world is None or bit_exact))
    # A numerical difference is not silently called exact for real-valued outputs.
    return dict(method=name,verified=verified,bit_exact=bit_exact,differences=differences,
        decisions=decisions,peak_error=max_abs,peak_value=max_output,reference_loss=baseline,
        resident_loss=measured,records=len(x),world=world is not None,load_s=load_s,
        setup_s=setup,build=kernel.profile,host=host,device=cost,batch=batch,device_batch=device,
        test_period_s=total/len(x),amortization_calls=breakeven,
        layout=kernel.layout(issue.kind,1),batch_layout=kernel.layout(issue.kind,batch),
        core=kernel.layout(3,1),packed_bytes=kernel.buf.nbytes,
        bridge_bytes=0 if issue.z is None else issue.z.nbytes,
        scratch_bytes=sum(a.nbytes for a in (issue.raw,issue.obs,issue.drive,issue.out,issue.z,issue.counts) if a is not None))

def run(task,rev,folder,origin):
    folder=Path(folder)
    target=folder/(task+"-"+rev+".json")
    main=json.loads((folder/(task+"-"+TRAIN+".json")).read_text())
    assert main["status"]=="complete" and main["revision"]==TRAIN
    gpu=Engine(main["seed"],"build4")
    data,cut=tasks3.load(task,main["seed"])
    if data["meta"]!=main["source"]:raise ValueError("different data")
    n=data["ntrain"]
    gpu.configure(main["plan"]["batch"],main["plan"]["ticks"],data["family"]=="end_class")
    # The measurement window is one validation pass. Keep the same number of
    # launches for the two baseline loads, even in the saturated comparison.
    repeat=n-cut
    world=world_for(task,data) if task in ("control","forecast") else None
    if target.exists():
        report=json.loads(target.read_text())
        if report["status"]=="complete":emit("done",task);return
    else:
        report=dict(task=task,revision=rev,parent=TRAIN,serve=[],status="running",
                    ticks=main["plan"]["ticks"],repeat=repeat,gpu=gpu.profile["gpu"],sm=gpu.sms)
        if origin:
            report["isolation"]=source_match(gpu,main["plan"]["ticks"],repeat)
            save(target,report)
    completed={r["method"] for r in report["serve"]}
    for name in dict.fromkeys(("direct","combined",main["selection"])):
        if name in completed:continue
        path=folder/(task+"-"+TRAIN+"-"+name+".npz")
        r=serving(task,data,gpu,path,name,n,world,repeat)
        report["serve"].append(r)
        save(target,report)
        emit("answer",task,name,r["verified"],r["bit_exact"],r["peak_error"],r["host"],r["layout"])
    report["status"]="complete"
    save(target,report)
    emit("done",task)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(*sys.argv[1:4],"--source" in sys.argv)
