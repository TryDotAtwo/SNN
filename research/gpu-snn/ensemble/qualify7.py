# SPDX-License-Identifier: Apache-2.0
"""Execution qualification only. No training or test-set selection."""
import sys,io,json,zipfile,urllib.request,copy,math
from pathlib import Path
import cupy as cp
from checkpoint_bundle import restore,BASE
from engine3 import Engine,F
from bank7 import Bank
from upper7 import verify_schedule,Hierarchy,ClosedHierarchy
from peers import Peer
from cells import CellExpert
from cell_panel import Dataset
from ensemble7 import Ensemble

SOURCE="46bbfb2002318bde76854994ff384e5796f74673"
CODE="f908b095c9cf5e4c4c01a279aa6d15d89c2996ab"

def archive(name,root):
    file="weights_shape_"+name+"-"+CODE+".zip"
    path=root/file
    if not path.exists():
        url="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"+SOURCE+"/research/gpu-snn/ensemble/generation6/"+file
        with urllib.request.urlopen(url,timeout=60) as f:raw=f.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            meta=json.loads(z.read("manifest.json"))
            if meta["revision"]!=CODE or meta["task"]!=name:raise ValueError("archive")
        path.write_bytes(raw)
    return path

def qualify(task,root,gpu,base):
    ds=Dataset(task,42,base,gpu)
    p=ds.q
    src=archive(task,root)
    with zipfile.ZipFile(src) as z:models=json.loads(z.read("manifest.json"))["models"]
    for label,row in models.items():
        if row["peer"]:continue
        e,_=restore(src,label,gpu)
        # Perturb one copy's thresholds to detect accidental CTA-wide sharing.
        twin=copy.copy(e);w=e.weights[0].copy();w[-1984:]*=2
        twin.weights=(w,*e.weights[1:])
        x=cp.asarray(ds.sample[:2],F)
        period=(p.t+1)//2
        bank=Bank([e,twin],len(x),width=2,split=True)
        bank.verify(x)
        if cp.array_equal(bank.response[0],bank.response[1]):raise ArithmeticError("uninformative twin")
        q=copy.copy(p)
        q.d=2*p.k;q.t=math.ceil(p.t/period) if p.end else p.t
        q.mu=cp.zeros(q.d,F);q.sd=cp.ones(q.d,F)
        m=Peer(q,"RadLIF",hidden=cp.cuda.runtime.getDeviceProperties(0)["warpSize"]*2)
        check=verify_schedule(bank,m,x,period)
        ctrl=cp.ones((m.h+1,2),F)
        svc=Hierarchy(bank,m,period,ctrl,"address").capture()
        if not cp.isfinite(svc(x)).all():raise ArithmeticError("graph")
        print("QUALIFIED",task,label,check,bank.profile["regs"],bank.profile["local"],flush=True)
        if label==BASE and task=="image":
            # One input, 504 warps. Copies test execution only.
            big=Bank([e,twin]*252,1,width=1)
            big(x[:1]);cp.cuda.get_current_stream().synchronize()
            print("SCALE",big.n,big.profile["regs"],big.profile["local"],big.profile["warps_per_sm"],flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1]);g=Engine(42,"cell_build",study=True);base=Engine(42,"warp_build")
    for task in sys.argv[2:]:qualify(task,root,g,base)
