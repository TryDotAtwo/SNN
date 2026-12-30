# SPDX-License-Identifier: Apache-2.0
"""Exercise the public repeated-serving call on a fitted closed-loop model."""
import sys,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from decode_cost import PARENT
from engine3 import Engine
from train3 import Problem
from peer_run import reload_private,save
from contacts3 import Expert
from run3 import world_for
import tasks3

def run(revision,folder):
    root=Path(folder)
    key="symbol-"+PARENT
    src=json.loads((root/(key+".json")).read_text())
    name=src["selection"]["warp"]["choice"]
    seed=src["seed"];data,cut=tasks3.load("symbol",seed)
    p=Problem(Engine(seed,"warp_build"),data["x"],data["y"],data["mask"],cut,seed,data["family"])
    p.centre_readout()
    weights=reload_private(root/("private-"+key)/name,None,name)
    expert=Expert(p,weights,name)
    x=data["x"][cut:cut+1]
    env=world_for("symbol",data)
    bound=expert.prepare(1,env)
    y=bound.predict(x)
    ref=expert.predict(x,env)
    equal=bool(np.array_equal(y,ref))
    if not equal or bound.path!="resident" or bound.readout_plan["action"]!="cooperative":
        raise RuntimeError("closed public path failed")
    report=dict(task="api_decode",revision=revision,parent=PARENT,status="complete",
                method=name,equal=equal,decisions=y.shape[1],logits=y.size,gpu=p.gpu.profile["gpu"],
                plan=bound.readout_plan,path=bound.path)
    save(root/("api_decode-"+revision+".json"),report)
    print(report)

if __name__=="__main__":
    with threadpool_limits(limits=1):run(*sys.argv[1:3])
