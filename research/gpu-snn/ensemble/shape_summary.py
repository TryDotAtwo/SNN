# SPDX-License-Identifier: Apache-2.0
"""Recreate shape comparisons without access to weights or examples."""
import json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import peer_summary as src

REV="f908b095c9cf5e4c4c01a279aa6d15d89c2996ab"
BASE="lif-0-fast-factor"
TASKS=src.TASKS[:10]
src.BASE="/research/gpu-snn/ensemble/generation6/"

def collect(d):
    name=d["task"][6:];models=d["choices"];rows={}
    if set(d["fits"])!=set(models.values()):raise ValueError("frozen shortlist")
    for slot,measures in d["test"].items():
        valid=d["valid"][slot]
        b=measures[BASE]["batch"]
        pick=d["picks"].get(slot)
        if pick is not None:
            allowed=[k for k,r in valid.items() if k!=models["peer"] and
                    (k==BASE or r["omit_one"] is not None and max(r["omit_one"])<=1)]
            expected=min(allowed,key=lambda k:(valid[k]["loss"],valid[k]["mean_us"],k))
            if pick!=expected:raise ValueError("test-dependent choice")
        elif not slot.startswith("generate_"):raise ValueError("missing decision")
        out={}
        for k,r in measures.items():
            if r["records"]!=d["test_n"] or r["batch"]!=b:raise ValueError("coverage")
            loss=r["loss"]
            z=dict(median_us=r["median_us"],mean_us=r["mean_us"],service_s=r["elapsed_s"],
                   records_per_s=d["test_n"]/r["elapsed_s"],setup_s=r["setup_s"],
                   ratio=r["ratio"],omit_one=r["omit_one"],val_ratio=valid[k]["ratio"],
                   validation_loss=valid[k]["loss"],loss=loss,training_s=d["fits"][k]["train_s"])
            if loss is not None:
                z["quality"]=src.shown(name,loss)
                z["improved"]=loss<measures[BASE]["loss"]
                if name in ("events","image","series","memory"):
                    n=round((1-loss)*d["test_n"])
                    z.update(correct=n,us_per_correct=r["elapsed_s"]*1e6/n if n else None)
            for key in ("max_abs","records_changing_class","different_records"):
                if key in r:z[key]=r[key]
            out[k]=z
        rows[slot]=dict(pick=pick,batch=b,calls=measures[BASE]["calls"],methods=out)
    return dict(gpu=d["gpu"],test_n=d["test_n"],choices=models,rows=rows,elapsed_s=d["elapsed_s"])

def main(snapshot,rev,root):
    def read(t):return collect(src.read(snapshot,"shape_"+t,REV))
    with ThreadPoolExecutor(len(TASKS)) as jobs:
        tasks=dict(zip(TASKS,jobs.map(read,TASKS)))
    result=dict(task="shape_summary",status="complete",revision=rev,snapshot=snapshot,
        source=REV,comparisons=tasks,fits=sum(len(set(t["choices"].values())) for t in tasks.values()))
    for t,v in tasks.items():
        print(t,v["test_n"],[(s,r["pick"],r["calls"]) for s,r in v["rows"].items()])
        for s,r in v["rows"].items():
            if "us_per_correct" in r["methods"][BASE]:
                print("per correct",s,[(k,round(z["us_per_correct"],2) if z["correct"] else None)
                   for k,z in r["methods"].items()])
    print("fits",result["fits"],flush=True)
    (Path(root)/("shape_summary-"+rev+".json")).write_text(json.dumps(result,allow_nan=False,sort_keys=True))

if __name__=="__main__":main(*sys.argv[1:])
