"""Full-data byte modelling comparison. Source, framing and objective in protocol.md."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import resource
import numpy as np
from bank import Bank, Events


def byte_events(path, length):
    raw=np.fromfile(path, dtype=np.uint8)
    n=(len(raw)-1)//length*length
    if not n: raise ValueError("no full sequence")
    starts=np.zeros(n,dtype=np.uint8)
    starts[::length]=1
    return Events(raw[:n],raw[1:n+1],starts)


def main():
    p=ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--length",type=int,required=True)
    p.add_argument("--width",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--sweeps",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    t0=perf_counter()
    train,valid=[byte_events(args.data/(k+".bin"),args.length) for k in ("train","validation")]
    def emit(**kw):
        result=dict(kw,elapsed_s=perf_counter()-t0,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(result),flush=True)
        with (args.out/"trace.jsonl").open("a") as fp: print(json.dumps(result),file=fp)
    emit(train=train.N,valid=valid.N,context=args.length,width=args.width,seed=args.seed)
    t=perf_counter()
    b=Bank.memoryless(train,args.width,256,args.seed,256)
    init=perf_counter()-t
    frozen=b.rules.copy()
    def report(model,mode,step,dt,stat):
        blob=model.pack().tobytes()
        (args.out/f"{mode}.{step}.bin").write_bytes(blob)
        t=perf_counter()
        val=model.evaluate(valid)
        emit(mode=mode,step=step,update_s=dt,stats=stat,validation=val,eval_s=perf_counter()-t,weight_payload=len(blob))
    report(b,"memoryless",0,init,{})
    for write in (False,True):
        b=Bank(frozen,256)
        for i in range(args.sweeps):
            t=perf_counter()
            stat=b.fit_step(train,write)
            dt=perf_counter()-t
            report(b,"joint" if write else "read",i+1,dt,stat)
            if stat["after"]==stat["before"]:break


if __name__=="__main__": main()
