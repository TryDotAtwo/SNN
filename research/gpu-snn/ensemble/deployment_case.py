# SPDX-License-Identifier: Apache-2.0
"""Exercise a name-independent fit/serve path on real training and unseen arrays."""
import json
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
import auto
import sources
from device import Device

with threadpool_limits(limits=1):
    seed=42
    data=sources.load("series",seed)
    n=data["ntrain"]
    d=Device(seed)
    plan=auto.fit(data["x"][:n],data["y"][:n],family=data["family"],seed=seed,
                  require_spikes=True,device=d)
    test=data["x"][n:]
    out=plan.predict(test)
    # A fresh physical input must not depend on the number of simultaneous records.
    if not np.array_equal(out[:1],plan.predict(test[:1])): raise RuntimeError("batch contract")
    summary=dict(task="series",scope="deployment",revision=sys.argv[1],gpu=d.name,
                 status="complete",fit_s=plan.fit_seconds,plan=plan.name,
                 val=min(r["val_loss"] for r in plan.evidence),
                 fitted=len(plan.evidence),scheduled=plan.last,
                 correct=int((out[:,-1].argmax(1)==data["y"][n:,-1].argmax(1)).sum()),
                 records=len(test),single_equal=True)
    print(json.dumps(summary))
    Path(sys.argv[2]).write_text(json.dumps(summary))
