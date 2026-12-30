# SPDX-License-Identifier: Apache-2.0
"""One immutable run per single-GPU task. Write only population summaries."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from matrix import save,show
from device2 import Array
from study2 import Trial
import evaluate


def run(name,revision,path,warps,seed):
    start=perf_counter()
    report=dict(task=name,revision=revision,seed=seed,status="preparing",
                versions=dict(numpy=np.__version__,cupy=cp.__version__,
                              runtime=cp.cuda.runtime.runtimeGetVersion(),
                              driver=cp.cuda.runtime.driverGetVersion()))
    def checkpoint():
        report["elapsed_s"]=perf_counter()-start+report.get("preserved_s",0.)
        save(path,report)
    before=perf_counter()
    dev=Array(seed)
    report.update(device=dev.constraints,setup_s=perf_counter()-before)
    before=perf_counter()
    task=evaluate.adapters[name].load(name,seed)
    report.update(source=task["meta"],prepare_task_s=perf_counter()-before)
    trial=Trial(name,task,seed,dev,report,checkpoint)
    trial.configure(warps)
    old=os.environ.get("RESUME_PREFIX")
    if old:
        prior=json.loads(Path(old).read_text())
        identity=("task","seed","source","shape","fit","warps","widths")
        if any(prior[k]!=report[k] for k in identity) or prior["device"]["gpu"]!=dev.name:
            raise ValueError("incompatible continuation")
        if prior["revision"]!=revision and prior["revision"]!=os.environ.get("COMPATIBLE_SOURCE"):
            raise ValueError("explicitly identify unchanged completed sections")
        if prior.get("finished"):
            for k in ("rows","architectures","reference","structure","genetics","feedback","stream","finished"):
                report[k]=prior[k]
            report["preserved_s"]=prior["elapsed_s"]
            report["previous"]=dict(revision=prior["revision"],rows=len(prior["rows"]),
                                    paired_predictions_restored=False,previous=prior.get("previous"))
    show("ready",task=name,shape=report["shape"],gpu=dev.name,widths=trial.sizes,
         regs=dev.cap[0][0]["regs"],local=dev.cap[0][0]["local"])
    checkpoint()
    trial.run()
    show("complete",task=name,rows=len(report["rows"]),seconds=report["elapsed_s"],
         best=report["summary"]["best_deployable"],snn=report["selected_snn"]["choice"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=sorted(evaluate.adapters))
    p.add_argument("--revision",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42,help="source study seed")
    p.add_argument("--warps",type=int,default=None,help="fixed-size experimental contract")
    args=p.parse_args()
    with threadpool_limits(limits=1):
        run(args.task,args.revision,args.out,args.warps,args.seed)
