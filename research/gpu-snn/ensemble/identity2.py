# SPDX-License-Identifier: Apache-2.0
"""Does the upper SNN need sender identity? Additional cells of the 2x2 comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits

import evaluate,learn,head2
from device import wait
from device2 import Array
from study2 import Trial
from matrix import save,show
from summarize2 import summarize

EXTRA=r"""
    if(kind==4){
        // A lane owns one post-synaptic LIF. Every input is broadcast from
        // the same address. Each row of 32 weights is one coalesced request.
        // The controller's ABI is unchanged and this path never issues returns.
        const float* direct=syn+70*32;
        float a=syn[32*32+lane];
        #pragma unroll 4
        for(int i=0;i<j.w;++i) a=fmaf(x[i],direct[i*32+lane],a);
        #pragma unroll 4
        for(int d=0;d<32;++d)
            a=fmaf(__shfl_sync(full,h.trace,d),syn[32*(33+d)+lane],a);
        h.v=fmaf(j.leak,h.v,a);
        h.last=float(h.v>=1.f);
        if(h.last) h.v=0;
        h.trace=fmaf(j.leak,h.trace,h.last);
        if(j.hidden) j.hidden[index*32+lane]=h.trace;
        return 0;
    }
"""


def build():
    # Reuse the immutable producer, reference, world and their SASS. Only
    # recompile the standalone consuming warp. No change to the local network.
    src=Path("build2").resolve()
    dst=Path("identity_build").resolve()
    dst.mkdir(exist_ok=True)
    meta=json.loads((src/"build.json").read_text())
    start=time.perf_counter()
    header=(src/"native.cuh").read_text()
    start_at=header.index("    const int g=j.w/width;")
    (dst/"native.cuh").write_text(header[:start_at]+EXTRA+header[start_at:])
    (dst/"heads.cu").write_text((src/"heads.cu").read_text())
    flags=["nvcc","-std=c++17","-O3","-lineinfo","-arch=sm_"+meta["arch"],
           "-Xcompiler=-fPIC","-I"+str(Path.cwd())]
    subprocess.run(flags+["-c",str(dst/"heads.cu"),"-o",str(dst/"heads.o")],check=True)
    objs=[str(src/(f+".o")) for f in ("population","sync","region_relay","trajectory")]
    subprocess.run(flags+["--shared",str(dst/"heads.o"),*objs,"-lcuda",
                          "-o",str(dst/"native.so")],check=True)
    # Do not attribute the previous consumer object's statistics to this build.
    meta["objects"].pop("heads.cu",None)
    meta.update(extra_build_seconds=time.perf_counter()-start)
    (dst/"build.json").write_text(json.dumps(meta))


def train(t,z,width):
    x=t.fitrows(z["message"])
    w=x.shape[1]
    folded=learn.fold(head2.grouped(x,width or 1))
    beta,lam=learn.ridge(folded,t.Y)
    district=(cp.arange(w)//(width or 1))%32
    # Expand only for the existing world ABI. This leaves exactly 32 free
    # coefficients per output plus intercept. It is not a latency lower bound.
    coeff=cp.vstack((beta[district],beta[-1]))
    yield "fold_linear",dict(kind=0,k=t.k,coeff=coeff,lam=lam,free_coefficients=beta.size)
    syn=cp.zeros((70+w,32),cp.float32)
    syn[65,0]=4
    syn[65,1]=1
    beta,lam=head2.affine(x,t.Y,t.seed)
    syn[70:]=beta[:-1]
    syn[32]=beta[-1]
    m=head2.decoder(t,z,syn)
    m.update(input_lambda=lam,cells=32,recurrence_norm=0.)
    yield "direct_lif",m
    syn=syn.copy()
    prior=head2.previous(t,z["hidden"])
    beta,lam=head2.affine(cp.concatenate((x,prior),axis=1),t.Y,t.seed)
    syn[70:]=beta[:w]
    syn[32]=beta[-1]
    syn[33:65]=beta[w:-1]
    m=head2.decoder(t,z,syn)
    m.update(input_lambda=lam,cells=32,recurrence_norm=float(cp.linalg.norm(syn[33:65])))
    yield "direct_recurrent",m


def add_heads(t,recipe,z,width):
    start=time.perf_counter()
    for kind,model in train(t,z,width):
        wait()
        elapsed=time.perf_counter()-start
        t.score(kind,width,recipe,z,kind,use=model)
        t.report["rows"][-1]["train_head_s"]=elapsed
        start=time.perf_counter()


class IdentityTrial(Trial):
    def run(self):
        for width in [0]+self.sizes:
            recipe=self.recipe(width,"local" if width else "connected")
            z=self.execute(recipe)
            add_heads(self,recipe,z,width)
            del z
            self.finish_section(width)
        self.report["status"]="complete"
        self.report["summary"]=summarize(self.report)
        self.checkpoint()
        return self.best


def run(args):
    begin=time.perf_counter()
    build()
    primary=json.loads(args.primary.read_text())
    assert primary["task"]==args.task and primary["status"]=="complete"
    seed=primary["seed"]
    dev=Array(seed,"identity_build")
    data=evaluate.adapters[args.task].load(args.task,seed)
    r=dict(task=args.task,seed=seed,revision=args.revision,source=data["meta"],
           parent=primary["revision"],device=dev.constraints)
    def checkpoint():
        r["elapsed_s"]=time.perf_counter()-begin
        save(args.out,r)
    t=IdentityTrial(args.task,data,seed,dev,r,checkpoint)
    t.configure(primary["warps"])
    if any(r[k]!=primary[k] for k in ("source","widths","fit","shape","emit","interval")):
        raise ValueError("mismatched conditions")
    t.run()
    show("complete",task=args.task,rows=len(r["rows"]),seconds=r["elapsed_s"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=sorted(evaluate.adapters))
    p.add_argument("--revision",required=True)
    p.add_argument("--primary",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    with threadpool_limits(limits=1):
        run(p.parse_args())
