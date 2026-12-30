# SPDX-License-Identifier: Apache-2.0
"""Preserve source identity in the learned two-level controller and decoder."""
import argparse, concurrent.futures, json, math, re, subprocess, time
from pathlib import Path
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits
from matrix import save,show
from device2 import Array
from device import wait
from study2 import Trial
from identity2 import EXTRA,train
import learn,evolve2,head2,evaluate
from summarize2 import summarize


def build():
    src=Path("build2").resolve()
    dst=Path("skip_build").resolve()
    dst.mkdir(exist_ok=True)
    meta=json.loads((src/"build.json").read_text())
    start=time.perf_counter()
    header=(src/"native.cuh").read_text()
    pos=header.index("    const int g=j.w/width;")
    rest=header[pos:].replace("    const float previous=h.trace;", """
    if(kind==5){
        const float* direct=syn+70*32;
        #pragma unroll 4
        for(int i=0;i<j.w;++i) a=fmaf(x[i],direct[i*32+lane],a);
    }
    const float previous=h.trace;""").replace("const float* address=syn+70*32;",
        "const float* address=syn+70*32+(kind==5 ? j.w*32 : 0);")
    if "kind==5 ?" not in rest: raise ValueError("controller layout changed")
    (dst/"native.cuh").write_text(header[:pos]+EXTRA+rest)
    flags=["nvcc","-std=c++17","-O3","-lineinfo","-arch=sm_"+meta["arch"],
           "-Xcompiler=-fPIC","-Xptxas=-v","-I"+str(Path.cwd().parents[2]),
           "-I"+str(Path.cwd()),"-I"+str(src),
           "-DHYBRID_REGION_RESIDENT_CTAS=46","-DHYBRID_REGION_COMPUTE_WARPS=11"]
    def unit(name):
        code=(src/(name+".cu")).read_text()
        cu=dst/(name+".cu")
        cu.write_text(code)
        obj=dst/(name+".o")
        ret=subprocess.run(flags+["-c",str(cu),"-o",str(obj)],text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if ret.returncode: raise RuntimeError(ret.stdout[:1500])
        code=subprocess.check_output(["cuobjdump","--dump-sass",str(obj)],text=True)
        spills=re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",ret.stdout)
        meta["objects"][name+".cu"]=dict(hmma=len(re.findall(r"\bHMMA\b",code)),
            hfma2=len(re.findall(r"\bHFMA2\b",code)),
            max_spill_stores=max([int(a) for a,b in spills] or [0]),
            max_spill_loads=max([int(b) for a,b in spills] or [0]))
        return str(obj)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        units=list(pool.map(unit,("population","heads")))
    objs=[str(src/(f+".o")) for f in ("sync","region_relay","trajectory")]
    subprocess.run(flags+["--shared",*units,*objs,"-lcuda","-o",str(dst/"native.so")],check=True)
    meta["extra_build_seconds"]=time.perf_counter()-start
    (dst/"build.json").write_text(json.dumps(meta))


def skip(t,z,width):
    # Keep intermediate neurons from the ordinary hierarchy, training their
    # electrical input scaler from the same fitting rows and no extra channels.
    x=t.fitrows(z["message"])
    raw=learn.fold(head2.grouped(x,width))
    w=x.shape[1]
    syn=cp.zeros((70+w,32),cp.float32)
    syn[65,1]=width
    keep=math.exp(-math.sqrt(-math.log(z.j.leak))) if 0<z.j.leak<1 else 0.
    sd=raw.std(0)
    syn[66]=.5/cp.where(sd>0,sd,1)
    syn[67]=.5-raw.mean(0)*syn[66]
    syn[68]=1-keep
    syn[69]=keep
    syn[65,0]=3
    h=t.fitrows(t.dev.head(z,syn))
    syn[65,0]=5
    def stage(features):
        beta,lam=head2.affine(features,t.Y,t.seed)
        syn[:32]=beta[:32]
        syn[32]=beta[-1]
        syn[70:]=beta[32:w+32]
        if features.shape[1]>w+32: syn[33:65]=beta[w+32:-1]
        return lam
    stage(cp.concatenate((h,x),axis=1))
    prev=head2.previous(t,t.dev.head(z,syn))
    lam=stage(cp.concatenate((h,x,prev),axis=1))
    m=head2.decoder(t,z,syn)
    m.update(cells=64,input_lambda=lam,recurrence_norm=float(cp.linalg.norm(syn[33:65])),
             direct_norm=float(cp.linalg.norm(syn[70:])),middle_norm=float(cp.linalg.norm(syn[:32])))
    return m


def timed(t,z,width,tag,recipe,model_fn):
    before=time.perf_counter()
    m=model_fn()
    wait()
    elapsed=time.perf_counter()-before
    t.score(tag,width,recipe,z,tag,use=m)
    t.report["rows"][-1]["train_head_s"]=elapsed
    return m


def direct(t,z,width):
    return next(m for name,m in train(t,z,width) if name=="direct_recurrent")


class Cross(Trial):
    def compare(self,width):
        key="skip_"+str(width)
        r=self.recipe(width)
        base=self.execute(r)
        donors,detail=evolve2.bridges(self,base,width)
        self.report["structure"][key]=detail
        genes,summary=evolve2.population(self,base,r,("evolution",))
        self.report["genetics"][key]=summary
        del base
        rr=dict(r,**evolve2.express(self.dev,genes["evolution"]))
        del genes
        isolated=self.execute(rr)
        timed(self,isolated,width,"evolved_direct",rr,lambda:direct(self,isolated,width))
        del isolated
        full=dict(rr,link="learned",donors=donors)
        z=self.execute(full)
        timed(self,z,width,"coupled_direct",full,lambda:direct(self,z,width))
        core=timed(self,z,width,"combined_skip",full,lambda:skip(self,z,width))
        info={}
        self.report["feedback"][key]=info
        for period in (self.interval,2*self.interval):
            if period>=self.t: continue
            ctrl,detail=head2.controller(self,z,width,core,period)
            info[str(period)]=detail
            modes=[("full_open",1),("full",2),("wrong_address",3),("wrong_content",4)]
            if period!=self.interval:
                modes=[("full_sparse",2)]
            first=None
            for tag,mode in modes:
                tag="skip_"+tag
                if not self.archive and mode!=2: continue
                act=dict(full,loop=mode,syn=ctrl,interval=period)
                other=self.execute(act)
                if mode==1 and not bool(cp.array_equal(other["message"],z["message"])):
                    raise RuntimeError("communication-only return affected local spikes")
                # No metric gets to fit a decoder on validation or test data.
                # First use the same frozen readout to isolate causal effects.
                self.score(tag,width,act,other,"hierarchy",use=core,deploy=mode==2)
                details=self.report["architectures"][f"{tag}/{width}"]
                changes=other["message"]!=z["message"]
                details["changed_fraction"]=float(changes.mean())
                cut=period//self.emit
                if bool(changes[:,:cut].any()): raise RuntimeError("noncausal command")
                words=other["commands"][:,cut-1:other.j.slots-1:cut]
                valid=words!=np.uint32(0xffffffff)
                details["address_count"]=int(cp.unique(words[valid]>>1).size)
                details["positive_fraction"]=float((words[valid]&1).mean())
                if mode==1: first=words[:,0].copy()
                if first is not None and mode!=1:
                    initial=words[:,0]
                    if mode==3:
                        expected=cp.where(first==np.uint32(0xffffffff),first,
                                          ((((first>>1)+1)%(self.w//width))<<1)|(first&1))
                    elif mode==4:
                        expected=cp.where(first==np.uint32(0xffffffff),first,first^1)
                    else: expected=first
                    if not bool(cp.array_equal(initial,expected)):
                        raise RuntimeError("initial command control mismatch")
                    details["first_command_control"]=True
                if mode==2 and period==self.interval:
                    start=time.perf_counter()
                    refit=head2.decoder(self,other,core["syn"])
                    wait()
                    duration=time.perf_counter()-start
                    self.score("skip_readapt",width,act,other,"hierarchy",use=refit,
                               source=f"{tag}/{width}")
                    self.report["rows"][-1]["train_head_s"]=duration
                del other,words,changes,valid
        self.finish_section(key)


def selected(rows):
    # Fix one common width before examining any skip-projection results.
    candidates=[(r["val_loss"],r["latency_s"],r["width"]) for r in rows if r["variant"]=="evolution"]
    return min(candidates)[2]


class Extended(Cross):
    """Deployable search: same validation cut for every executable option."""
    def score(self,tag,width,recipe,z,kind,**kw):
        result=super().score(tag,width,recipe,z,kind,**kw)
        if tag in ("baseline","connected"):
            from identity2 import add_heads
            add_heads(self,recipe,z,width)
        return result

    def run(self):
        super().run()
        width=selected(self.report["rows"])
        if width<self.w and self.interval<self.t:
            self.compare(width)
        return self.best


def fit(x,y,*,family,seed,mask=None,max_loss=None,metric=None,require_spikes=False,
        device=None,fit_count=None,warps=None):
    """Fit on new arrays. No task name, test examples or GPU model switch.

    Input shape [record,tick,feature], y [record,tick,output]. metric returns
    a validation loss for (y,scores,mask). Pass ordered groups and a fit cut
    to avoid splitting entities. For model-based control supply an explicit
    validation loss. Timing in this entry point is for observed-input prediction.
    """
    x=np.ascontiguousarray(x,dtype=np.float32)
    y=np.ascontiguousarray(y,dtype=np.float32)
    if family not in {"end_class","step_class","regression"}: raise ValueError("family")
    if x.ndim!=3 or y.ndim!=3 or x.shape[:2]!=y.shape[:2] or not x.size or not y.size:
        raise ValueError("need matching record,tick axes")
    n=len(x)
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class": mask[:,:-1]=False
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=x.shape[:2] or not mask.any(1).all(): raise ValueError("mask")
    if family=="end_class" and (mask[:,:-1].any() or not mask[:,-1].all()):
        raise ValueError("one terminal target")
    data=dict(x=x,y=y,mask=mask,ntrain=n,private={},family=family)
    if fit_count is not None:
        if not 2<=fit_count<n: raise ValueError("fit_count")
        data["fit_count"]=int(fit_count)
    start=time.perf_counter()
    trainer=Extended(None,data,seed,device or Array(seed,"skip_build"),{},lambda:None)
    trainer.configure(warps,metric,max_loss,require_spikes)
    best=trainer.run()
    if best is None: raise ValueError("no plan meets the validation contract")
    best.evidence=trainer.candidates
    best.fit_seconds=time.perf_counter()-start
    return best


def run(args):
    begin=time.perf_counter()
    if not args.reuse_build: build()
    primary=json.loads(args.primary.read_text())
    assert primary["task"]==args.task and primary["status"]=="complete"
    seed=primary["seed"]
    dev=Array(seed,"skip_build")
    data=evaluate.adapters[args.task].load(args.task,seed)
    width=selected(primary["rows"])
    r=dict(task=args.task,seed=seed,revision=args.revision,source=data["meta"],
           parent=primary["revision"],selected_width=width,device=dev.constraints)
    def checkpoint():
        r["elapsed_s"]=time.perf_counter()-begin
        save(args.out,r)
    t=Cross(args.task,data,seed,dev,r,checkpoint)
    t.configure(primary["warps"])
    if any(r[k]!=primary[k] for k in ("source","fit","shape","emit","interval")) or width not in t.sizes:
        raise ValueError("mismatched conditions")
    t.compare(width)
    k="skip_"+str(width)
    r["changed_gene_counts_match"]=(
        primary["genetics"][str(width)]["changes"]["evolution"]==r["genetics"][k]["changes"]["evolution"])
    r["status"]="complete"
    r["summary"]=summarize(r)
    checkpoint()
    show("complete",task=args.task,width=width,rows=len(r["rows"]),seconds=r["elapsed_s"],
         matched=r["changed_gene_counts_match"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=sorted(evaluate.adapters))
    p.add_argument("--revision",required=True)
    p.add_argument("--reuse-build",action="store_true",help="same GPU and unchanged C++/CUDA sources only")
    p.add_argument("--primary",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    with threadpool_limits(limits=1):
        run(p.parse_args())
