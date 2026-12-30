# SPDX-License-Identifier: Apache-2.0
"""Recreate the comparison with independent SNNs from public aggregate archives. No CUDA needed."""
import io,json,sys,time,re,urllib.request,zipfile
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor

MAIN="fa456c48a4f8ed488e083aba92ed6ee430116d3d"
RESUME="534727c6036fa0705e3ec3580285ceb790e3b16f"
TASKS="image series forecast speech separation memory anomaly control symbol events shd nmnist".split()
ROOT="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"
BASE="/research/gpu-snn/ensemble/generation4/"

def read(ref,task,rev):
    url=ROOT+ref+BASE+task+"-"+rev+".zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=40) as stream:
                with zipfile.ZipFile(io.BytesIO(stream.read())) as z:
                    d=json.loads(z.read(task+".json"))
            break
        except OSError:
            if attempt==3:raise
            time.sleep(2**attempt)
    if (d["task"],d["status"],d["revision"])!=(task,"complete",rev):
        raise ValueError("invalid source "+task)
    return d


def shown(t,loss):
    if t in ("image","series","memory","events","shd","nmnist","anomaly"):return (1-loss)*100
    if t=="separation":return -loss
    return loss

def collect(d):
    t=d["task"]
    out=dict(task=t,revision=d["revision"],device=d["device"]["gpu"],fit=d["plan"]["fit"],
             validation_n=d["validation_n"],test_n=d["test_n"],updates=d["plan"]["updates"],
             ticks=d["plan"]["ticks"],d=d["plan"]["d"],k=d["plan"]["k"])
    methods={}
    for row in d["rows"]:
        s=row["service"]["records"]
        item={k:row[k] for k in ("method","family","neurons","inference_parameters","train_parameters",
               "best_step","best_train_s","search_s","train_s","val_loss","test_loss")}
        item.update(value=shown(t,row["test_loss"]),one_us=s[0]["host_median_s"]*1.e6,
            batch=s[-1]["batch"],batch_us=s[-1]["host_median_s"]*1.e6,
            one_device_us=1.e6*s[0]["device_s"] if "device_s" in s[0] else None,
            batch_device_us=1.e6*s[-1]["device_s"] if "device_s" in s[-1] else None,
            changed=sum(k.get("changed",0) for k in s),max_abs=max(k.get("max_abs",0.) for k in s))
        if "permuted" in row:item["permuted"]=row["permuted"]["accuracy"]*100
        methods[row["method"]]=item
    out["methods"]=methods
    out["choice"]={family:val["choice"] for family,val in d["selection"].items()}
    out["group_s"]={key:sum(r["model_setup_s"]+r["search_s"] for r in d["rows"]
                   if r["family"]==key) for key in out["choice"]}
    if "paired" in d:out["paired"]=d["paired"]
    a,b=[methods[out["choice"][g]] for g in ("warp","peer")]
    out.update(result=("warp" if a["test_loss"]<b["test_loss"] else
               "peer" if b["test_loss"]<a["test_loss"] else "tie"),
               latency_ratio=a["one_us"]/b["one_us"],batch_ratio=a["batch_us"]/b["batch_us"],
               search_ratio=out["group_s"]["warp"]/out["group_s"]["peer"])
    return out

def tables(rows):
    for r in rows:
        groups=r["choice"]
        names=[groups[k] for k in ("warp","peer","library") if k in groups]
        print(r["task"],r["fit"],r["validation_n"],r["test_n"],r["device"],r["updates"])
        for n in names:
            a=r["methods"][n]
            print(" ",n,"%.5f"%a["value"],a["inference_parameters"],a["best_step"],"%.3fs"%a["best_train_s"],
                 "%.2fus"%a["one_us"],a["batch"],"%.2fus"%a["batch_us"],a["changed"],"%.3g"%a["max_abs"])
        print(" all",*(k+"=%.4f"%v["value"] for k,v in r["methods"].items()))

def main(snapshot,revision,folder):
    def one(t):return collect(read(snapshot,t,RESUME if t=="nmnist" else MAIN))
    with ThreadPoolExecutor(max_workers=len(TASKS)) as executor:rows=list(executor.map(one,TASKS))
    tables(rows)
    core=rows[:10]
    summary=dict(quality={k:sum(r["result"]==k for r in core) for k in ("warp","tie","peer")},
        single_faster=sum(r["latency_ratio"]<1 for r in core),
        batch_faster=sum(r["batch_ratio"]<1 for r in core),
        single_ratio_median=median(r["latency_ratio"] for r in core),
        batch_ratio_median=median(r["batch_ratio"] for r in core),
        search_ratio_median=median(r["search_ratio"] for r in core),
        training_rows=sum(len(t["methods"]) for t in rows))
    print(summary,flush=True)
    report=dict(task="overview",revision=revision,status="complete",snapshot=snapshot,rows=rows,
                original_ten=summary)
    dest=Path(folder)/("overview-"+revision+".json")
    dest.write_text(json.dumps(report,sort_keys=True,allow_nan=False))

if __name__=="__main__":main(*sys.argv[1:])
