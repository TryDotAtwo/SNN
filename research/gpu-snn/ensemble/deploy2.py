# SPDX-License-Identifier: Apache-2.0
"""A public fit/predict invocation using arrays only, with no task or width hints."""
import json, sys, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from cross2 import fit
import sources

rev,out=sys.argv[1:]
with threadpool_limits(limits=1):
    ds=sources.load("series",42)
    x,y,n=ds["x"],ds["y"],ds["ntrain"]
    plan=fit(x[:n],y[:n],mask=ds["mask"][:n],family=ds["family"],seed=42)
    start=time.perf_counter()
    single=plan.predict(x[n:n+1])
    first=time.perf_counter()-start
    start=time.perf_counter()
    batch=plan.predict(x[n:])
    elapsed=time.perf_counter()-start
    if not np.array_equal(single,batch[:1]): raise RuntimeError("deployment batch discrepancy")
    report=dict(task="series",revision=rev,status="complete",test=len(batch),
                selected=plan.name,fit_s=plan.fit_seconds,options=len(plan.evidence),
                first_s=first,batch_s=elapsed,warps=plan.recipe["w"],
                width=plan.recipe["width"],cells=plan.recipe["w"]*plan.device.areas,
                matched=True,schedule=plan.last,
                correct=int((batch[:,-1].argmax(1)==y[n:,-1].argmax(1)).sum()))
    Path(out).write_text(json.dumps(report,allow_nan=False,sort_keys=True))
    print(report,flush=True)
