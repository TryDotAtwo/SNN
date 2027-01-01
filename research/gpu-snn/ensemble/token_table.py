# SPDX-License-Identifier: Apache-2.0
"""Reuse frozen categorical checkpoints. Measure table, direct and unmixed service."""
from pathlib import Path
import sys,json,math,time
import numpy as np
from threadpoolctl import threadpool_limits
from engine3 import Engine
from contacts3 import Expert
from cells import REFERENCE
from run3 import world_for,save
from cell_confirm import compare
from cell_speed import pair_time,info,gpu_time
from cell_panel import ranked
from resident3 import bind_service
from peer_run import check_time
import tasks3

def build(m,n,world,count,table=None):
    t=time.monotonic()
    b=bind_service(m,n,world,remaining=count,table=table)
    b.raw.fill(0);b.capture()
    return b,time.monotonic()-t

def main(rev,parent,folder,finish):
    root=Path(folder);finish=float(finish)
    key="cells_symbol-"+parent
    d=json.loads((root/(key+".json")).read_text())
    if d["revision"]!=parent or d["status"]!="complete":raise ValueError("frozen source")
    seed=d["seed"]
    g=Engine(seed,"cell_build",study=True)
    if g.profile["gpu"]!=d["device"]["gpu"]:raise ValueError("device changed")
    def expert(name):return Expert.load(root/("private-"+key)/(name+".npz"),g)
    rows=[r for r in d["rows"] if r.get("status")=="work_complete"]
    # Inspect the prior free choice, plus exactly one validation-selected
    # ordinary LIF per representational width for scaling at constant state.
    names=[d["selection"]["any"]]
    for width in sorted({r["banks"] for r in rows if r["banks"]}):
        names.append(ranked([r for r in rows if r["law"]=="lif" and r["banks"]==width])["name"])
    specs=list(dict.fromkeys(names))
    task,cut=tasks3.load("symbol",seed);u=task["ntrain"]
    if d["plan"]["fit"]!=cut or d["validation_n"]!=u-cut:raise ValueError("development split")
    world=world_for("symbol",task)
    if world[0]!=3:raise ValueError("discrete dynamics")
    ref=expert(REFERENCE.name)
    rounds=math.ceil(math.sqrt(u-cut))
    profile=dict(task="token_table",status="profiling",parent=parent,revision=rev,gpu=g.profile["gpu"],
        free=d["selection"]["any"],records=[],test_n=d["test_n"],ticks=ref.p.t,classes=ref.p.k)
    def sample(i,n):
        raw=task["x"][i:i+n]
        x=np.zeros((n,ref.p.t,ref.p.d),np.float32);x[:len(raw),0]=raw[:,0]
        return x
    for n in sorted({1,min(d["plan"]["batch"],u-cut)}):
        x=sample(cut,n)
        base,tbase=build(ref,n,world,rounds)
        base.predict(x)
        for spec in specs:
            check_time(finish)
            model=expert(spec)
            if model.mix is None:continue
            direct,a=build(model,n,world,rounds,False)
            cached,b=build(model,n,world,rounds)
            if not cached.kernel.table:raise RuntimeError("table not active "+str(cached.mixer_plan))
            trial=cached.predict(x)
            original=direct.predict(x)
            if not np.isfinite(trial).all() or not np.array_equal(trial,original):
                raise ArithmeticError(("different closed logits",spec,n,float(np.max(np.abs(trial-original)))))
            # Same graph at every legal feedback token, plus first rows not on a simplex.
            if n>1:
                width=model.p.k
                inputs=np.vstack((np.eye(width,dtype=np.float32),
                                  np.zeros((1,width),np.float32),np.full((1,width),1./width,np.float32)))
                for offset in range(0,len(inputs),n):
                    y=x.copy();v=inputs[offset:offset+n];y[:len(v),0]=v
                    if not np.array_equal(cached.predict(y),direct.predict(y)):
                        raise ArithmeticError("different arbitrary initial row")
            original_pair=pair_time(direct,cached,x,rounds,False)
            relative=pair_time(base,cached,x,rounds,False)
            times=[gpu_time(m,rounds) for m in [base,direct,cached]]
            held=compare(base,cached,lambda i,j:sample(u+i,j),n,d["test_n"],finish)
            prior=next(r for r in rows if r["name"]==spec)
            row=dict(model=spec,loss=prior["test_loss"],val_loss=prior["val_loss"],
                batch=n,banks=model.plan.banks,setup_s=[tbase,a,b],direct=info(direct),
                optimized=info(cached),reference=info(base),device_us=times,
                table_to_direct=original_pair,table_to_baseline=relative,held=held,
                exact=True,choice=cached.mixer_plan)
            profile["records"].append(row)
            print("table",n,spec,round(original_pair["median_ratio"],5),round(relative["median_ratio"],5),
                [round(r,4) for r in held["order_ratio"]],row["optimized"]["layout"],flush=True)
            del direct,cached
    profile["status"]="complete"
    save(root/("token_table-"+rev+".json"),profile)

if __name__=="__main__":
    with threadpool_limits(limits=1):main(*sys.argv[1:])
