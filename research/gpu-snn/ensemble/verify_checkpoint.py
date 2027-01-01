# SPDX-License-Identifier: Apache-2.0
"""Read immutable public checkpoints back from HF, then instantiate every declared model."""
from pathlib import Path
import hashlib,io,json,re,sys,urllib.request,zipfile
from engine3 import Engine
from checkpoint_bundle import restore

def verify(root,snapshot,files):
    if not re.fullmatch("[a-f0-9]{40}",snapshot):raise ValueError("expected immutable HF snapshot")
    gpu=None
    for filename in files:
        if not re.fullmatch("weights_(?:initial_shape_[a-z]+|shape_[a-z]+|cell_api)-[a-f0-9]{40}\\.zip",filename):raise ValueError("archive name")
        u="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"+snapshot+"/research/gpu-snn/ensemble/generation6/"+filename
        with urllib.request.urlopen(u,timeout=60) as f:data=f.read()
        expected=(Path(root)/filename).read_bytes()
        if hashlib.sha256(data).digest()!=hashlib.sha256(expected).digest():raise ValueError("different archive")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            meta=json.loads(z.read("manifest.json"))
        if meta["revision"]!=filename[-44:-4]:raise ValueError("wrong source")
        if gpu is None:gpu=Engine(meta["seed"],"cell_build",study=True)
        for label in meta["models"]:
            m,w=restore(io.BytesIO(data),label,gpu)
            if w is None:
                if m.plan.name!=meta["models"][label]["plan"]:raise ValueError("plan")
            elif (m.kind!=label or w[0].shape!=(m.p.d+1,m.h) or w[-1].shape!=(m.h+1,m.p.k)):
                raise ValueError("control")
        print("RESTORED",filename.split("-")[0],len(data),list(meta["models"]),flush=True)

if __name__=="__main__":verify(sys.argv[1],sys.argv[2],sys.argv[3:])
