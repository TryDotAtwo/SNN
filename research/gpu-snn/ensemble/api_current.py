# SPDX-License-Identifier: Apache-2.0
"""A bounded public-API example on handwritten digits from the training set. No test labels."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threadpoolctl import threadpool_limits
import numpy as np
from train3 import fit
from engine3 import Engine
from contacts3 import Expert
import tasks3
from run3 import save

def example(folder,revision):
    data,cut=tasks3.load("image",42)
    n=data["ntrain"]
    x,y=data["x"][:n],data["y"][:n]
    engine=Engine(42,"warp_build")
    # One pass suffices to exercise selection. Do not use this as a budget
    # for judging the quality of the fitted architecture.
    selected=fit(x,y,seed=42,family=data["family"],mask=data["mask"][:n],
                 fit_count=cut,engine=engine,passes=1,structures=('current','current_factor'))
    with TemporaryDirectory() as dest:
        file=Path(dest)/"expert.npz"
        selected.save(file)
        resumed=Expert.load(file,engine)
        size=file.stat().st_size
    if not np.array_equal(selected.adapt.get(),resumed.adapt.get()):raise RuntimeError("slow state missing")
    ref=selected.predict(x[cut:])
    if not np.array_equal(ref,resumed.predict(x[cut:])):raise RuntimeError("portable model mismatch")
    updated=resumed.finetune(x,y,seed=42,mask=data["mask"][:n],fit_count=cut,passes=1)
    if not hasattr(updated,"adapt"):raise RuntimeError("lost adaptive state in warm training")
    b=updated.prepare(batch=n-cut)
    z=b.predict(x[cut:])
    oracle=updated.predict(x[cut:])
    errors=int(np.count_nonzero(z.argmax(-1)!=oracle.argmax(-1)))
    if errors or b.path!="resident":raise RuntimeError(("service",errors,b.path,getattr(b,"reason",None)))
    out=dict(task="api_current",checkpoint=True,status="complete",revision=revision,public_call=True,
             training_rows=cut,validation_rows=n-cut,source=data["meta"],passes=1,
             candidates=[r["method"] for r in selected.evidence],winner=selected.name,bytes=size,
             warm_candidates=[r["method"] for r in updated.evidence],warm_winner=updated.name,
             output_shape=list(z.shape),path=b.path,changed_decisions=errors,
             max_abs_delta=float(np.abs(z-oracle).max()),checkpoint_equal=True)
    save(Path(folder)/("api_current-"+revision+".json"),out)
    print("api",out["winner"],out["warm_winner"],out["candidates"],out["path"],out["changed_decisions"],out["bytes"])

if __name__=="__main__":
    with threadpool_limits(limits=1):example(sys.argv[1],sys.argv[2])
